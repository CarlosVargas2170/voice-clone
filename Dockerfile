# syntax=docker/dockerfile:1
#
# voice-clone (XTTS v2) for Jetson Orin — JetPack 6.x (L4T R36, CUDA 12.6, Ubuntu 22.04, aarch64).
#
# - Must be built on an arm64 host (the Jetson itself, or an arm64 CI runner).
#   It does NOT build on an x86 server: the base image and the torch wheels are aarch64-only.
# - Must run with the NVIDIA container runtime (`runtime: nvidia`, see docker-compose.yml).
#
# Replicates what deploy/install.sh does on bare metal, inside the image.

ARG BASE_IMAGE=nvcr.io/nvidia/l4t-jetpack:r36.4.0

# ---------------------------------------------------------------------------
# Builder: compiles/installs every Python dependency into /opt/venv
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS builder

# PyTorch for Jetson isn't on standard PyPI (download.pytorch.org wheels are x86_64).
# The jp6/cu126 segment must match the CUDA version shipped in BASE_IMAGE.
ARG TORCH_INDEX_URL=https://pypi.jetson-ai-lab.io/jp6/cu126
ARG TORCH_VERSION=2.8.0
ARG TORCHVISION_VERSION=0.23.0
ARG TORCHAUDIO_VERSION=2.8.0

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev build-essential pkg-config git \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

RUN pip install --upgrade pip setuptools wheel

# 1) Jetson torch build first, so it's the one that stays installed.
RUN pip install --index-url "${TORCH_INDEX_URL}" \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} torchaudio==${TORCHAUDIO_VERSION}

# 2) Project dependencies. The constraints file stops TTS from replacing the Jetson
#    torch with a generic PyPI build while resolving its own dependencies.
COPY requirements.txt /tmp/requirements.txt
RUN printf 'torch==%s\ntorchvision==%s\ntorchaudio==%s\n' \
        "${TORCH_VERSION}" "${TORCHVISION_VERSION}" "${TORCHAUDIO_VERSION}" > /tmp/constraints.txt \
    && pip install -r /tmp/requirements.txt -c /tmp/constraints.txt \
    # TTS pins numpy==1.22.0 only at install time; numpy<2 is what torch 2.8 needs.
    && pip install "numpy<2"

# 3) torch>=2.6 defaults torch.load(weights_only=True), which breaks loading the XTTS
#    checkpoint. TTS==0.22.0 doesn't pass it, so force weights_only=False (same patch as install.sh).
RUN TTS_IO_FILE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/TTS/utils/io.py" \
    && if ! grep -q "weights_only" "$TTS_IO_FILE"; then \
           sed -i '/is_local = os.path.isdir(path) or os.path.isfile(path)/i\    kwargs.setdefault("weights_only", False)' "$TTS_IO_FILE"; \
       fi \
    && grep -q "weights_only" "$TTS_IO_FILE"

# 4) setuptools>=81 dropped pkg_resources, and librosa 0.10 (pulled in by TTS) still imports it
#    on `from TTS.api import TTS`. The `pip install --upgrade setuptools` above pulls the latest,
#    so pin it back down. Kept as its own step so the torch/TTS layers above stay cached.
RUN pip install "setuptools<81"

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Accepts the Coqui CPML license non-interactively (otherwise the first model download hangs on input()).
    COQUI_TOS_AGREED=1 \
    TTS_HOME=/data/models \
    VOICE_CLONE_MODEL_DIR=/data/models \
    VOICE_CLONE_SPEAKERS_DIR=/data/speakers \
    VOICE_CLONE_LOG_DIR=/data/logs

# alsa-utils: aplay for /synthesize/play. libasound2-plugins: the ALSA "pulse" device, so aplay
# can play through the host's PulseAudio. ffmpeg + libsndfile1: audio decoding for training.
# libopenblas0 + libgomp1: the Jetson torch wheel links them dynamically (on bare metal
# they come preinstalled with JetPack, in the image they don't).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 alsa-utils libasound2-plugins ffmpeg libsndfile1 curl libopenblas0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY auth.py config.py gpu_queue.py voice_engine.py server.py ./

RUN mkdir -p /data/models /data/speakers /data/logs

# Fail the build now (not at runtime) if anything the service imports is broken.
# Runs in the final stage so it checks exactly what will run. First lists every unresolved
# shared lib at once (skipping the GPU driver libs, which the nvidia runtime mounts from the
# host when the container starts), then imports the app itself (server -> voice_engine ->
# TTS.api -> librosa ...), the same chain uvicorn runs on start. The model isn't loaded
# here: that happens on the startup event, not on import.
RUN SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && MISSING="$(find "$SITE/torch" "$SITE/torchaudio" "$SITE/torchvision" -name '*.so*' -type f -exec ldd {} + 2>/dev/null \
        | grep 'not found' | grep -v -E 'libcuda\.so|libnvidia|libnvrm|libnvos|libnvsci|libnvsoc|libnvtegra|libnvdla|libnvcucompat' | sort -u)" \
    && if [ -n "$MISSING" ]; then echo "WARNING, unresolved shared libraries:"; echo "$MISSING"; fi \
    && python -c "import torch, server; assert torch.version.cuda, 'torch is not a CUDA build'; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    # server.py creates its log file on import; don't ship it in the image.
    && rm -f /data/logs/service.log

EXPOSE 9000

# /health only answers once the model is loaded. The first start downloads ~2GB, hence the long start period.
HEALTHCHECK --interval=30s --timeout=10s --start-period=15m --retries=3 \
    CMD curl -fsS http://127.0.0.1:9000/health || exit 1

# One worker only: the model and the GPU queue are per-process singletons.
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "9000", "--workers", "1"]
