# storystudio-ltx-dub

RunPod serverless worker exposing two LTX-2 pipelines — see
[Lightricks/LTX-2](https://github.com/Lightricks/LTX-2):

- **Dub**: `DubItPipeline` (`packages/ltx-pipelines/src/ltx_pipelines/dubit.py`) — re-voices
  an existing video (re-dubbing / rephrasing with matched lip movements and speaker identity).
  Triggered by `input.reference_video_url`.
- **Image+audio-to-video**: `A2VidPipelineTwoStage`
  (`packages/ltx-pipelines/src/ltx_pipelines/a2vid_two_stage.py`) — animates a still image to
  a given audio track (e.g. a portrait photo + a voice recording). Triggered by
  `input.image_url` + `input.audio_url`.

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

This pulls ~119GB total:
- `ltx-2.3-22b-distilled-fp8.safetensors` (distilled transformer, fp8, from `Lightricks/LTX-2.3-fp8`) — 29.5GB — used by Dub
- `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` (from `Lightricks/LTX-2.3`) — 1GB — used by both pipelines
- `ltx-2.3-22b-dev-fp8.safetensors` (non-distilled transformer, fp8, from `Lightricks/LTX-2.3-fp8`) — 29.1GB — used by image+audio-to-video's stage 1
- `ltx-2.3-22b-distilled-lora-384-1.1.safetensors` (from `Lightricks/LTX-2.3`) — 7.6GB — used by image+audio-to-video's stage 2
- Gemma-3-12B text encoder + tokenizer, into `gemma-3-12b/` (from `Lightricks/LTX-2` — shared across the 19B/22B lines and both pipelines) — 49GB
- The Dub-It IC-LoRA from `Lightricks/LTX-2.3-22b-IC-LoRA-DubIt` (**gated** — accept its terms on Hugging Face and set `HF_TOKEN` before running this script) — 2.5GB — used by Dub

Recommended volume size: **150GB** (covers the ~119GB of models, ~31GB
headroom for temp files during inference and future model updates).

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

Both modes require `height` and `width` divisible by 64 (LTX-2's two-stage-pipeline
constraint — verified against `assert_resolution` in `ltx_pipelines/utils/helpers.py`).
Routing is based on which fields are present in `input`: `reference_video_url` runs
Dub; `image_url` + `audio_url` runs image+audio-to-video.

### Dub (`reference_video_url`)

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

Frame count/fps are derived from the reference video automatically.

### Image+audio-to-video (`image_url` + `audio_url`)

```json
{
  "input": {
    "image_url": "https://.../portrait.jpg",
    "audio_url": "https://.../voice.mp3",
    "prompt": "A woman speaking clearly, professional studio lighting",
    "height": 1024,
    "width": 1536,
    "seed": 42,
    "num_frames": 121,
    "frame_rate": 24,
    "image_strength": 1.0,
    "image_frame_idx": 0,
    "audio_start_time": 0.0,
    "negative_prompt": "optional, defaults to LTX-2's own default",
    "num_inference_steps": 30,
    "project_id": "optional",
    "frame_id": "optional"
  }
}
```

Only `image_url`, `audio_url`, `prompt`, `height`, `width` are required; everything
else has a default matching LTX-2's own `LTX_2_3_PARAMS`. `num_frames` is snapped to
the required `8k+1` form automatically. `audio_max_duration` defaults to the video's
own duration (`num_frames / frame_rate`) if not given.

Both modes return `{"video_url": "...", "gen_time_s": 12.3}` (plus `"cold_start": true`
on a worker's first request per pipeline — each pipeline loads independently).
