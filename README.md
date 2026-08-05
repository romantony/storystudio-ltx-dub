# storystudio-ltx-dub

RunPod serverless worker wrapping LTX-2's `DubItPipeline` (re-voicing / dubbing with
matched lip movements and speaker identity) — see
[Lightricks/LTX-2](https://github.com/Lightricks/LTX-2), `packages/ltx-pipelines/src/ltx_pipelines/dubit.py`.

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
python ltx-dub/scripts/download_models.py --target /runpod-volume
```

This pulls (~30GB total in fp8):
- `ltx-2-19b-distilled-fp8.safetensors` (distilled transformer, fp8)
- `ltx-2-spatial-upscaler-x2-1.0.safetensors`
- Gemma-3-12B text encoder + tokenizer (merged into `gemma-3-12b/`)
- The Dub-It IC-LoRA from `Lightricks/LTX-2.3-22b-IC-LoRA-DubIt`

**Note:** the merged `gemma-3-12b/` layout is a best-effort guess at what
`DubItPipeline`'s `--gemma-root` expects (a flat dir with both weights and
tokenizer files). Verify this against the actual load error on first run —
adjust `download_models.py` if the pipeline expects a different layout.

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

Also: if `Lightricks/LTX-2` or `Lightricks/LTX-2.3-22b-IC-LoRA-DubIt` are gated
on Hugging Face, `download_models.py` (step 1) needs an `HF_TOKEN` env var to
authenticate — not needed by the serverless worker itself, only the one-time
volume population step.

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
