"""Download the LTX-2 Dub-It model files onto the RunPod network volume.

Run this once per volume (e.g. from a throwaway pod with the volume attached)
before pointing the serverless worker at it:

    python scripts/download_models.py --target /runpod-volume

Total download: ~119GB. Every file is fetched with hf_hub_download(local_dir=...),
which writes straight to the target directory without going through the
HF_HOME cache, so nothing is duplicated on disk.

The checkpoint and spatial upscaler come from the Lightricks/LTX-2.3 (22B)
line, not Lightricks/LTX-2 (19B): the Dub-It IC-LoRA's model card lists
base_model: Lightricks/LTX-2.3, and a LoRA finetuned against the 22B
transformer won't have matching shapes against the 19B one. The Gemma-3-12B
text encoder is shared across both lines and still comes from Lightricks/LTX-2.

Also pulls the "dev" (non-distilled) 22B checkpoint and the separate
distilled LoRA-384, needed by A2VidPipelineTwoStage (image+audio-to-video):
its stage 1 runs full multi-step CFG-guided sampling, so it needs the
non-distilled checkpoint, with the distilled LoRA applied only in stage 2
for speed — LTX-2's standard two-stage pattern. DubItPipeline is the one
pipeline that needs neither of these two extra files.

Only the transformers-format Gemma-3-12B shards (text_encoder/model-*.safetensors)
are pulled, not the diffusion_pytorch_model-* duplicate that also lives in the
LTX-2 repo (~52GB, different key namespace — DubItPipeline's GEMMA_LLM_KEY_OPS
only remaps "language_model.model." keys, which live in the model-* shards).
gemma_root is left with its native text_encoder/ and tokenizer/ subfolders;
DubItPipeline's loader locates files with a recursive glob, so no flattening
is needed.

The Dub-It IC-LoRA repo is gated — accept its terms on Hugging Face, then set
HF_TOKEN (or run `huggingface-cli login`) before running this script, or the
LoRA download will fail with a 401.
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

HF_TOKEN = os.environ.get("HF_TOKEN")

GEMMA_REPO = "Lightricks/LTX-2"
CHECKPOINT_REPO = "Lightricks/LTX-2.3-fp8"
LTX_2_3_REPO = "Lightricks/LTX-2.3"
DUBIT_LORA_REPO = "Lightricks/LTX-2.3-22b-IC-LoRA-DubIt"

GEMMA_TEXT_ENCODER_SHARDS = [f"text_encoder/model-{i:05d}-of-00011.safetensors" for i in range(1, 12)]
GEMMA_FILES = [
    *GEMMA_TEXT_ENCODER_SHARDS,
    "text_encoder/model.safetensors.index.json",
    "tokenizer/added_tokens.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/preprocessor_config.json",
    "tokenizer/processor_config.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer.model",
    "tokenizer/tokenizer_config.json",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="/runpod-volume")
    parser.add_argument("--hf-token", default=HF_TOKEN, help="Defaults to the HF_TOKEN env var")
    args = parser.parse_args()
    target = Path(args.target)
    target.mkdir(parents=True, exist_ok=True)

    if not args.hf_token:
        print(
            "ERROR: no HF token given. The Dub-It IC-LoRA repo is gated — accept its terms at "
            "https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-DubIt, then set HF_TOKEN "
            "or pass --hf-token.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Downloading distilled fp8 checkpoint (22B, ~29.5GB)...")
    hf_hub_download(CHECKPOINT_REPO, "ltx-2.3-22b-distilled-fp8.safetensors", local_dir=target, token=args.hf_token)

    print("Downloading spatial upscaler (~1GB)...")
    hf_hub_download(
        LTX_2_3_REPO, "ltx-2.3-spatial-upscaler-x2-1.1.safetensors", local_dir=target, token=args.hf_token
    )

    print("Downloading dev fp8 checkpoint for image+audio-to-video (22B, ~29.1GB)...")
    hf_hub_download(CHECKPOINT_REPO, "ltx-2.3-22b-dev-fp8.safetensors", local_dir=target, token=args.hf_token)

    print("Downloading distilled LoRA-384 for image+audio-to-video stage 2 (~7.6GB)...")
    hf_hub_download(
        LTX_2_3_REPO, "ltx-2.3-22b-distilled-lora-384-1.1.safetensors", local_dir=target, token=args.hf_token
    )

    print("Downloading Gemma-3-12B text encoder + tokenizer (~49GB)...")
    gemma_dir = target / "gemma-3-12b"
    gemma_dir.mkdir(exist_ok=True)
    for filename in GEMMA_FILES:
        hf_hub_download(GEMMA_REPO, filename, local_dir=gemma_dir, token=args.hf_token)

    print("Downloading Dub-It IC-LoRA (~2.5GB)...")
    lora_file = hf_hub_download(
        DUBIT_LORA_REPO, "ltx-2.3-22b-ic-lora-dubit-0.9.safetensors", local_dir=target, token=args.hf_token
    )
    # Keep the filename the handler expects stable even if the source repo
    # bumps its own version suffix (e.g. -0.9 -> -1.0) later.
    expected = target / "ltx-2.3-22b-ic-lora-dubit.safetensors"
    if Path(lora_file) != expected and not expected.exists():
        Path(lora_file).rename(expected)

    print(f"Done. Model files are in {target}")


if __name__ == "__main__":
    main()
