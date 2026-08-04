FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/hf-cache \
    MODEL_BASE=/runpod-volume \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PATH=/app/ltx-2/.venv/bin:$PATH

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip python3.11-dev \
        git curl ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python  python  /usr/bin/python3.11 1 \
    && curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# Pin to a known-good commit/tag once you've validated a build; "main" tracks upstream.
ARG LTX2_REF=main
RUN git clone --depth 1 --branch ${LTX2_REF} https://github.com/Lightricks/LTX-2.git /app/ltx-2

WORKDIR /app/ltx-2
RUN uv sync --frozen --no-group dev

RUN /app/ltx-2/.venv/bin/pip install --no-cache-dir runpod boto3 huggingface_hub

COPY src/handler.py /handler.py

CMD ["python", "-u", "/handler.py"]
