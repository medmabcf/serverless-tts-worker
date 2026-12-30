# RunPod Serverless worker: Resemble AI Chatterbox-Turbo (350M) voice cloning.
# chatterbox-tts 0.1.7 pins torch 2.6.0, so use the matching official PyTorch image (CUDA 12.4, Python 3.11).
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MODEL_DIR=/models/chatterbox-turbo

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 git ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python dependencies (chatterbox's own pins), then chatterbox itself without its extra deps
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt && \
    pip install --no-cache-dir --no-deps "chatterbox-tts==0.1.7"

# Bake the model into the image, pinned to a known revision: workers start without a (billed) download
ARG MODEL_ID=ResembleAI/chatterbox-turbo
ARG MODEL_REVISION=749d1c1a46eb10492095d68fbcf55691ccf137cd
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='${MODEL_ID}', revision='${MODEL_REVISION}', local_dir='${MODEL_DIR}', \
allow_patterns=['*.safetensors', '*.json', '*.txt', '*.pt', '*.yaml'])"

# Fail the build early (free) instead of at the first paid job: load the model once on CPU.
ARG SMOKE_TEST=1
RUN if [ "$SMOKE_TEST" = "1" ]; then \
      python -c "from chatterbox.tts_turbo import ChatterboxTurboTTS as T; \
m = T.from_local('${MODEL_DIR}', 'cpu'); print('smoke test ok, sr =', m.sr)"; \
    fi

COPY pipeline.py handler.py /app/

CMD ["python", "-u", "/app/handler.py"]
