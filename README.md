# storystudio-ltx-dub

RunPod serverless worker wrapping LTX-2's `DubItPipeline` (re-voicing / dubbing with
matched lip movements and speaker identity) — see
[Lightricks/LTX-2](https://github.com/Lightricks/LTX-2), `packages/ltx-pipelines/src/ltx_pipelines/dubit.py`.

Runs the **22B** checkpoint (`Lightricks/LTX-2.3` line), not the 19B one —
the Dub-It IC-LoRA (`Lightricks/LTX-2.3-22b-IC-LoRA-DubIt`) is finetuned
against `Lightricks/LTX-2.3`, and its weight shapes don't match the 19B model.

Target GPU: **RTX PRO 6000 Blackwell (96GB)** — fits the fp8 checkpoint + Gemma-3-12B
text encoder fully resident (`OFFLOAD_MODE=none`) and gets native FP8 tensor-core
acceleration via `--quantization fp8-scaled-mm`.

## License

LTX-2 is distributed under Lightricks' Community License (see the
[LTX-2 repo LICENSE](https://github.com/Lightricks/LTX-2/blob/main/LICENSE)). Commercial
use is free under $10M annual revenue; above that, a paid commercial license is required.
Attachment A use-restrictions apply (no training competing commercial models on outputs,
etc.) — review before serving this to third parties.

## Setup

### 1. Download model files onto the RunPod network volume

From a pod with the target volume attached:

```bash
pip install huggingface_hub
export HF_TOKEN=hf_...   # accept the Dub-It LoRA's terms first, see below
python ltx-dub/scripts/download_models.py --target /runpod-volume
```

This pulls ~82GB total:
- `ltx-2.3-22b-distilled-fp8.safetensors` (distilled transformer, fp8, from `Lightricks/LTX-2.3-fp8`) — 29.5GB
- `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` (from `Lightricks/LTX-2.3`) — 1GB
- Gemma-3-12B text encoder + tokenizer, into `gemma-3-12b/` (from `Lightricks/LTX-2` — shared across the 19B/22B lines) — 49GB
- The Dub-It IC-LoRA from `Lightricks/LTX-2.3-22b-IC-LoRA-DubIt` (**gated** — accept its terms on Hugging Face and set `HF_TOKEN` before running this script) — 2.5GB

Recommended volume size: **150GB** (covers the ~82GB of models plus headroom
for temp files during inference and future model updates).

**Note on the Gemma download:** `Lightricks/LTX-2`'s `text_encoder/` folder
contains the Gemma-3-12B weights in two duplicate formats — a diffusers-style
`diffusion_pytorch_model-*` set and a transformers-style `model-*` set.
`DubItPipeline`'s loader (`GEMMA_LLM_KEY_OPS`) only recognizes the
transformers-style keys, so `download_models.py` fetches only the `model-*`
shards (~49GB) — pulling both would silently add ~52GB of unused weights.
`gemma_root` keeps the repo's native `text_encoder/`/`tokenizer/` subfolders;
the pipeline's loader finds files with a recursive glob, so no flattening is
needed.

### 2. Build and push the image

Push to `master` and GitHub Actions builds + pushes to Docker Hub automatically
(`.github/workflows/ltx-dub-dockerhub.yml`), same pattern as the other
storystudio RunPod workers. Requires `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN`
repo secrets.

To build locally instead:

```bash
docker build -t romantony/ltx-dub:local -f ltx-dub/Dockerfile ltx-dub
docker push romantony/ltx-dub:local
```

### 3. RunPod endpoint

Create a serverless endpoint on the RTX PRO 6000 Blackwell pool, image
`romantony/ltx-dub:latest`, network volume mounted at `/runpod-volume`, env vars:

**Required** (handler reads these via `os.environ[...]` — missing any of them
crashes the container on cold start):
- `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`

**Effectively required** (default is silently wrong — `output_url` comes back
malformed without `R2_PUBLIC_URL`, and uploads land in the wrong bucket without
`R2_BUCKET_NAME`):
- `R2_PUBLIC_URL` — public base URL for the R2 bucket
- `R2_BUCKET_NAME` — defaults to `e2e-storystudio` if unset

**Optional** (safe defaults already baked into the image):
- `QUANTIZATION=fp8-scaled-mm` (default)
- `OFFLOAD_MODE=none` (default — safe at 96GB; use `cpu` on smaller cards)
- `MODEL_BASE=/runpod-volume` (default; only override for a non-standard mount path)
- `LOG_LEVEL=INFO` (default)

Also: `Lightricks/LTX-2.3-22b-IC-LoRA-DubIt` is gated on Hugging Face —
`download_models.py` (step 1) needs an `HF_TOKEN` env var (after accepting the
repo's terms) to authenticate, or that download 401s. Not needed by the
serverless worker itself, only the one-time volume population step.

## API

```json
{
  "input": {
    "reference_video_url": "https://.../source.mp4",
    "prompt": "A woman speaking clearly in English, matching the original delivery",
    "height": 704,
    "width": 1216,
    "seed": 42,
    "reference_strength": 1.0,
    "project_id": "optional",
    "frame_id": "optional"
  }
}
```

`height` must be divisible by 64, `width` by 32 (LTX-2 constraint). Frame count/fps
are derived from the reference video automatically.

Returns `{"video_url": "...", "gen_time_s": 12.3}`.
