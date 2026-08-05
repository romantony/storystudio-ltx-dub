import logging
import os
import subprocess
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import boto3
import runpod
import torch
from botocore.config import Config

from ltx_core.components.guiders import MultiModalGuiderParams
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.a2vid_two_stage import A2VidPipelineTwoStage
from ltx_pipelines.dubit import DubItPipeline, _snap_frames_to_8k1
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT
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

# Image+audio-to-video (A2VidPipelineTwoStage) needs the non-distilled "dev"
# checkpoint: its stage 1 runs full multi-step CFG-guided sampling, not the
# fixed few-step schedule distilled models are tuned for. The distilled LoRA
# is applied only in stage 2, to speed up the upscale/refine pass. This is
# LTX-2's standard two-stage pattern — DubItPipeline above is the one
# pipeline that needs neither (see LTX-2 GitHub README's model list).
A2V_CHECKPOINT = os.path.join(MODEL_BASE, "ltx-2.3-22b-dev-fp8.safetensors")
A2V_DISTILLED_LORA = os.path.join(MODEL_BASE, "ltx-2.3-22b-distilled-lora-384-1.1.safetensors")
# Matches LTX_2_3_PARAMS defaults in ltx_pipelines.utils.constants.
A2V_VIDEO_GUIDER_PARAMS = MultiModalGuiderParams(
    cfg_scale=3.0, stg_scale=1.0, rescale_scale=0.7, modality_scale=3.0, skip_step=0, stg_blocks=[28],
)
A2V_DEFAULT_NUM_INFERENCE_STEPS = 30

# fp8-scaled-mm needs a checkpoint with .weight_scale tensors (the *-fp8 checkpoints above)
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
_a2v_pipe: Optional[A2VidPipelineTwoStage] = None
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


def _guess_ext(url: str, default: str) -> str:
    ext = os.path.splitext(urlparse(url).path)[1]
    return ext if ext else default


def _ensure_stereo_audio(path: str) -> str:
    """LTX-2's audio VAE conv_in is hardcoded for 2-channel input (weight shape
    [.., 2, ..]) — mono sources (e.g. single-speaker TTS output) fail with a
    channel-count mismatch at encode time. Force stereo unconditionally; a
    no-op cost for already-stereo sources."""
    fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-ac", "2", out_path],
        check=True, capture_output=True,
    )
    return out_path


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


def get_a2v_pipeline() -> A2VidPipelineTwoStage:
    global _a2v_pipe
    if _a2v_pipe is None:
        for p, label in [
            (A2V_CHECKPOINT, "dev checkpoint"),
            (A2V_DISTILLED_LORA, "distilled LoRA (384)"),
            (SPATIAL_UPSAMPLER, "spatial upsampler"),
            (GEMMA_ROOT, "gemma root"),
        ]:
            if not Path(p).exists():
                raise FileNotFoundError(f"Missing {label} at {p} — run scripts/download_models.py first")

        LOGGER.info("Loading A2VidPipelineTwoStage (quantization=%s, offload=%s)", QUANTIZATION, OFFLOAD_MODE.value)
        t0 = time.time()

        quant_policy = (
            QuantizationKind(QUANTIZATION).to_policy(A2V_CHECKPOINT) if QUANTIZATION else None
        )
        distilled_lora = [LoraPathStrengthAndSDOps(A2V_DISTILLED_LORA, 1.0, LTXV_LORA_COMFY_RENAMING_MAP)]

        _a2v_pipe = A2VidPipelineTwoStage(
            checkpoint_path=A2V_CHECKPOINT,
            distilled_lora=distilled_lora,
            spatial_upsampler_path=SPATIAL_UPSAMPLER,
            gemma_root=GEMMA_ROOT,
            loras=[],
            quantization=quant_policy,
            offload_mode=OFFLOAD_MODE,
        )
        LOGGER.info("A2V pipeline ready in %.1fs", time.time() - t0)
    return _a2v_pipe


def _run_dub(inp: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, Any]:
    cold_start = _pipe is None
    pipe = get_pipeline()

    reference_video_src = inp["reference_video_url"]
    prompt = inp.get("prompt")
    if not prompt:
        return {"error": "input.prompt is required (describes the new speech/scene for the dub)"}
    height = inp.get("height")
    width = inp.get("width")
    if not height or not width:
        return {"error": "input.height and input.width are required (both must be divisible by 64)"}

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


def _run_image_audio_to_video(inp: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, Any]:
    cold_start = _a2v_pipe is None
    pipe = get_a2v_pipeline()

    image_src = inp["image_url"]
    audio_src = inp["audio_url"]
    prompt = inp.get("prompt")
    if not prompt:
        return {"error": "input.prompt is required (describes the video content/scene)"}
    height = inp.get("height")
    width = inp.get("width")
    if not height or not width:
        return {"error": "input.height and input.width are required (both must be divisible by 64)"}

    seed = int(inp.get("seed", 42))
    num_frames = _snap_frames_to_8k1(int(inp.get("num_frames", 121)))
    frame_rate = float(inp.get("frame_rate", 24.0))
    num_inference_steps = int(inp.get("num_inference_steps", A2V_DEFAULT_NUM_INFERENCE_STEPS))
    negative_prompt = inp.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT
    enhance_prompt = bool(inp.get("enhance_prompt", False))
    image_strength = float(inp.get("image_strength", 1.0))
    image_frame_idx = int(inp.get("image_frame_idx", 0))
    audio_start_time = float(inp.get("audio_start_time", 0.0))
    audio_max_duration = inp.get("audio_max_duration")
    audio_max_duration = float(audio_max_duration) if audio_max_duration is not None else (num_frames / frame_rate)

    t0 = time.time()
    local_image = download_to_tmp(image_src, _guess_ext(image_src, ".jpg"))
    local_audio_raw = download_to_tmp(audio_src, _guess_ext(audio_src, ".mp3"))
    local_audio = _ensure_stereo_audio(local_audio_raw)
    try:
        tiling_config = TilingConfig.default()
        video_chunks_number = get_video_chunks_number(num_frames, tiling_config)

        out_fd, out_path = tempfile.mkstemp(suffix=".mp4")
        os.close(out_fd)
        # See _run_dub's comment above: pipe(...) and encode_video(...) must share
        # one torch.inference_mode() scope, since `video` is a lazy generator whose
        # actual VAE decode runs inside encode_video, after pipe(...) has returned
        # and its own internal inference_mode scope has already closed.
        with torch.inference_mode():
            video, audio = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                height=int(height),
                width=int(width),
                num_frames=num_frames,
                frame_rate=frame_rate,
                num_inference_steps=num_inference_steps,
                video_guider_params=A2V_VIDEO_GUIDER_PARAMS,
                images=[ImageConditioningInput(path=local_image, frame_idx=image_frame_idx, strength=image_strength)],
                tiling_config=tiling_config,
                enhance_prompt=enhance_prompt,
                audio_path=local_audio,
                audio_start_time=audio_start_time,
                audio_max_duration=audio_max_duration,
            )
            encode_video(
                video=video,
                fps=frame_rate,
                audio=audio,
                output_path=out_path,
                video_chunks_number=video_chunks_number,
            )

        gen_time_s = round(time.time() - t0, 1)
        LOGGER.info("Image+audio-to-video completed in %.1fs", gen_time_s)

        key = inp.get("output_key") or build_asset_key(
            "video", "a2v", "mp4",
            inp.get("project_id"), inp.get("frame_id"), job.get("id"),
        )
        output_url = upload_video(out_path, key)
    finally:
        for p in (local_image, local_audio_raw, local_audio, locals().get("out_path")):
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


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        inp: Dict[str, Any] = job.get("input", {})

        if inp.get("image_url") and inp.get("audio_url"):
            return _run_image_audio_to_video(inp, job)
        if inp.get("reference_video_url"):
            return _run_dub(inp, job)
        return {
            "error": (
                "Provide either input.reference_video_url (dub an existing video's speech) "
                "or input.image_url + input.audio_url (animate a still image to given audio)."
            )
        }

    except Exception as exc:
        LOGGER.error("%s", exc, exc_info=True)
        return {"error": str(exc), "traceback": __import__("traceback").format_exc()}


runpod.serverless.start({"handler": handler})
