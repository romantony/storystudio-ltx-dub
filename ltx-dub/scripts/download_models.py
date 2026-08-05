"""Download the LTX-2 Dub-It model files onto the RunPod network volume.

Run this once per volume (e.g. from a throwaway pod with the volume attached)
before pointing the serverless worker at it:

    python scripts/download_models.py --target /runpod-volume

Total download: ~79GB. Every file is fetched with hf_hub_download(local_dir=...),
which writes straight to the target directory without going through the
HF_HOME cache, so nothing is duplicated on disk.

Only the transformers-format Gemma-3-12B shards (text_encoder/model-*.safetensors)
are pulled, not the diffusion_pytorch_model-* duplicate that also lives in the
LTX-2 repo (~52GB, different key namespace — DubItPipeline's GEMMA_LLM_KEY_OPS
only remaps "language_model.model." keys, which live in the model-* shards).
gemma_root is left with its native text_encoder/ and tokenizer/ subfolders;
DubItPipeline's loader locates files with a recursive glob, so no flattening
is needed.
"""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

BASE_REPO = "Lightricks/LTX-2"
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
    args = parser.parse_args()
    target = Path(args.target)
    target.mkdir(parents=True, exist_ok=True)

    print("Downloading distilled fp8 checkpoint (~27GB)...")
    hf_hub_download(BASE_REPO, "ltx-2-19b-distilled-fp8.safetensors", local_dir=target)

    print("Downloading spatial upscaler (~1GB)...")
    hf_hub_download(BASE_REPO, "ltx-2-spatial-upscaler-x2-1.0.safetensors", local_dir=target)

    print("Downloading Gemma-3-12B text encoder + tokenizer (~49GB)...")
    gemma_dir = target / "gemma-3-12b"
    gemma_dir.mkdir(exist_ok=True)
    for filename in GEMMA_FILES:
        hf_hub_download(BASE_REPO, filename, local_dir=gemma_dir)

    print("Downloading Dub-It IC-LoRA (~2.5GB)...")
    lora_file = hf_hub_download(DUBIT_LORA_REPO, "ltx-2.3-22b-ic-lora-dubit-0.9.safetensors", local_dir=target)
    # Keep the filename the handler expects stable even if the source repo
    # bumps its own version suffix (e.g. -0.9 -> -1.0) later.
    expected = target / "ltx-2.3-22b-ic-lora-dubit.safetensors"
    if Path(lora_file) != expected and not expected.exists():
        Path(lora_file).rename(expected)

    print(f"Done. Model files are in {target}")


if __name__ == "__main__":
    main()
