"""Download the LTX-2 Dub-It model files onto the RunPod network volume.

Run this once per volume (e.g. from a throwaway pod with the volume attached)
before pointing the serverless worker at it:

    python scripts/download_models.py --target /runpod-volume
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

BASE_REPO = "Lightricks/LTX-2"
DUBIT_LORA_REPO = "Lightricks/LTX-2.3-22b-IC-LoRA-DubIt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="/runpod-volume")
    args = parser.parse_args()
    target = Path(args.target)
    target.mkdir(parents=True, exist_ok=True)

    print("Downloading distilled fp8 checkpoint...")
    hf_hub_download(BASE_REPO, "ltx-2-19b-distilled-fp8.safetensors", local_dir=target)

    print("Downloading spatial upsampler...")
    hf_hub_download(BASE_REPO, "ltx-2-spatial-upscaler-x2-1.0.safetensors", local_dir=target)

    print("Downloading Gemma-3-12B text encoder + tokenizer...")
    gemma_dir = target / "gemma-3-12b"
    gemma_dir.mkdir(exist_ok=True)
    snap = snapshot_download(
        BASE_REPO,
        allow_patterns=["text_encoder/*", "tokenizer/*"],
    )
    # DubItPipeline's --gemma-root expects one flat directory with both the
    # model weights and tokenizer files; the HF repo ships them in separate
    # subfolders, so merge them here. Verify against the pipeline's load
    # error on first run if the expected layout differs.
    for sub in ("text_encoder", "tokenizer"):
        for f in (Path(snap) / sub).iterdir():
            shutil.copy(f, gemma_dir / f.name)

    print("Downloading Dub-It IC-LoRA...")
    lora_file = hf_hub_download(DUBIT_LORA_REPO, "ltx-2.3-22b-ic-lora-dubit-0.9.safetensors", local_dir=target)
    # Keep the filename the handler expects stable even if the source repo
    # bumps its own version suffix (e.g. -0.9 -> -1.0) later.
    expected = target / "ltx-2.3-22b-ic-lora-dubit.safetensors"
    if Path(lora_file) != expected and not expected.exists():
        shutil.copy(lora_file, expected)

    print(f"Done. Model files are in {target}")


if __name__ == "__main__":
    main()
