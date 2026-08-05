import logging
import os
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import boto3
import runpod
import torch
from botocore.config import Config

from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.dubit import DubItPipeline, _snap_frames_to_8k1
from ltx_pipelines.utils.media_io import encode_video, get_videostream_metadata
from ltx_pipelines.utils.quantization_factory import QuantizationKind
from ltx_pipelines.utils.types import OffloadMode

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format='{"ts":"%(asctime)s","level":"%(levelname)s","component":"ltx-dub","message":"%(message)s"}',
)
LOGGER = logging.getLogger(__name__)

MODEL_BASE = os.environ.get("MODEL_BASE", "/runpod-volume")
# The Dub-It IC-LoRA is finetuned against Lightricks/LTX-2.3 (22B) — its model
# card lists base_model: Lightricks/LTX-2.3, not the 19B Lightricks/LTX-2 line.
# Checkpoint and upsampler must come from the matching 2.3/22B releases or the
# LoRA won't load (different transformer shapes).
DISTILLED_CHECKPOINT = os.path.join(MODEL_BASE, "ltx-2.3-22b-distilled-fp8.safetensors")
SPATIAL_UPSAMPLER = os.path.join(MODEL_BASE, "ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
GEMMA_ROOT = os.path.join(MODEL_BASE, "gemma-3-12b")
DUBIT_LORA = os.path.join(MODEL_BASE, "ltx-2.3-22b-ic-lora-dubit.safetensors")

# fp8-scaled-mm needs a checkpoint with .weight_scale tensors (the *-fp8 checkpoint above)
# and native FP8 tensor cores — matches Blackwell/Hopper, which the RTX PRO 6000 has.
QUANTIZATION = os.getenv("QUANTIZATION", "fp8-scaled-mm")
# NONE keeps everything resident on GPU; fine on a 96GB RTX PRO 6000 Blackwell.
# Switch to "cpu" if running on a smaller card.
OFFLOAD_MODE = OffloadMode(os.getenv("OFFLOAD_MODE", "none"))

R2_ACCOUNT_ID = os.environ["R2_ACCOUNT_ID"]
R2_ACCESS_KEY_ID = os.environ["R2_ACCESS_KEY_ID"]
R2_SECRET_ACCESS_KEY = os.environ["R2_SECRET_ACCESS_KEY"]
R2_BUCKET_NAME = os.environ.get("R2_BUCKET_NAME", "e2e-storystudio")
R2_PUBLIC_URL = os.environ.get("R2_PUBLIC_URL", "")

_pipe: Optional[DubItPipeline] = None
_r2 = None


def r2():
    global _r2
    if _r2 is None:
        _r2 = boto3.client(
            "s3",
            endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
            aws_access_key_id=R2_ACCESS_KEY_ID,
            aws_secret_access_key=R2_SECRET_ACCESS_KEY,
            config=Config(signature_version="s3v4"),
            region_name="auto",
        )
    return _r2


def upload_video(path: str, key: str) -> str:
    with open(path, "rb") as f:
        r2().put_object(Bucket=R2_BUCKET_NAME, Key=key, Body=f, ContentType="video/mp4")
    return f"{R2_PUBLIC_URL.rstrip('/')}/{key}"


def build_asset_key(category: str, asset_type: str, ext: str,
                     project_id: Optional[str], frame_id: Optional[str],
                     job_id: Optional[str]) -> str:
    """storystudio/{category}/{project_id}_{frame_id}_{asset_type}.{ext}, or
    storystudio/{category}/{timestamp}_{job_id}_{asset_type}.{ext} when
    project_id/frame_id (both optional request fields) aren't given."""
    if project_id and frame_id:
        name = f"{project_id}_{frame_id}_{asset_type}"
    else:
        name = f"{time.strftime('%Y%m%d%H%M%S')}_{job_id or uuid.uuid4().hex[:8]}_{asset_type}"
    return f"storystudio/{category}/{name}.{ext}"


def download_to_tmp(src: str, suffix: str) -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    req = urllib.request.Request(src, headers={"User-Agent": "python-ltx-dub/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(path, "wb") as out:
        out.write(resp.read())
    return path


def get_pipeline() -> DubItPipeline:
    global _pipe
    if _pipe is None:
        for p, label in [
            (DISTILLED_CHECKPOINT, "distilled checkpoint"),
            (SPATIAL_UPSAMPLER, "spatial upsampler"),
            (GEMMA_ROOT, "gemma root"),
            (DUBIT_LORA, "Dub-It IC-LoRA"),
        ]:
            if not Path(p).exists():
                raise FileNotFoundError(f"Missing {label} at {p} — run scripts/download_models.py first")

        LOGGER.info("Loading DubItPipeline (quantization=%s, offload=%s)", QUANTIZATION, OFFLOAD_MODE.value)
        t0 = time.time()

        quant_policy = (
            QuantizationKind(QUANTIZATION).to_policy(DISTILLED_CHECKPOINT) if QUANTIZATION else None
        )
        ic_lora = LoraPathStrengthAndSDOps(DUBIT_LORA, 1.0, LTXV_LORA_COMFY_RENAMING_MAP)

        _pipe = DubItPipeline(
            distilled_checkpoint_path=DISTILLED_CHECKPOINT,
            spatial_upsampler_path=SPATIAL_UPSAMPLER,
            gemma_root=GEMMA_ROOT,
            ic_lora=ic_lora,
            quantization=quant_policy,
            offload_mode=OFFLOAD_MODE,
        )
        LOGGER.info("Pipeline ready in %.1fs", time.time() - t0)
    return _pipe


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        cold_start = _pipe is None
        pipe = get_pipeline()
        inp: Dict[str, Any] = job.get("input", {})

        reference_video_src = inp.get("reference_video_url")
        if not reference_video_src:
            return {"error": "input.reference_video_url is required (video whose audio/lips get re-dubbed)"}
        prompt = inp.get("prompt")
        if not prompt:
            return {"error": "input.prompt is required (describes the new speech/scene for the dub)"}
        height = inp.get("height")
        width = inp.get("width")
        if not height or not width:
            return {"error": "input.height and input.width are required (height %64==0, width %32==0)"}

        seed = int(inp.get("seed", 42))
        reference_strength = float(inp.get("reference_strength", 1.0))
        enhance_prompt = bool(inp.get("enhance_prompt", False))

        t0 = time.time()
        local_video = download_to_tmp(reference_video_src, ".mp4")
        try:
            meta = get_videostream_metadata(local_video)
            tiling_config = TilingConfig.default()
            video_chunks_number = get_video_chunks_number(_snap_frames_to_8k1(meta.frames), tiling_config)

            out_fd, out_path = tempfile.mkstemp(suffix=".mp4")
            os.close(out_fd)
            # `video` is a lazy generator — the VAE decode only runs once encode_video
            # iterates it. DubItPipeline.__call__ has its own @torch.inference_mode(),
            # but that scope exits as soon as pipe(...) returns, before encode_video
            # runs. Wrapping both calls in one inference_mode block (matching LTX-2's
            # own dubit.py main()) keeps the decode inside inference mode too —
            # otherwise it fails with "Inference tensors do not track version counter."
            with torch.inference_mode():
                video, audio = pipe(
                    prompt=prompt,
                    seed=seed,
                    height=int(height),
                    width=int(width),
                    images=[],
                    reference_video_path=local_video,
                    reference_strength=reference_strength,
                    tiling_config=tiling_config,
                    enhance_prompt=enhance_prompt,
                )
                encode_video(
                    video=video,
                    fps=int(meta.fps),
                    audio=audio,
                    output_path=out_path,
                    video_chunks_number=video_chunks_number,
                )

            gen_time_s = round(time.time() - t0, 1)
            LOGGER.info("Dub completed in %.1fs", gen_time_s)

            key = inp.get("output_key") or build_asset_key(
                "video", "dub", "mp4",
                inp.get("project_id"), inp.get("frame_id"), job.get("id"),
            )
            output_url = upload_video(out_path, key)
        finally:
            for p in (local_video, locals().get("out_path")):
                if p and os.path.exists(p):
                    os.remove(p)

        torch.cuda.empty_cache()

        output: Dict[str, Any] = {
            "video_url": output_url,
            "gen_time_s": gen_time_s,
        }
        if cold_start:
            output["cold_start"] = True
        return output

    except Exception as exc:
        LOGGER.error("%s", exc, exc_info=True)
        return {"error": str(exc), "traceback": __import__("traceback").format_exc()}


runpod.serverless.start({"handler": handler})
