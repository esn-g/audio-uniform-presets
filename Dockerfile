FROM ubuntu:24.04

# System deps: Python, DawDreamer (JUCE), and Dexed download tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    libasound2t64 \
    libfreetype6 \
    libsndfile1 \
    libfftw3-double3 \
    libx11-6 \
    libxext6 \
    libxrandr2 \
    libxcursor1 \
    libxfixes3 \
    libxi6 \
    libxinerama1 \
    libxcomposite1 \
    libxrender1 \
    libgl1 \
    unzip \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Dexed VST3 plugin (v1.0.1 – Linux binary rebuilt 2026-03-15 for older glibc).
RUN wget -q https://github.com/asb2m10/dexed/releases/download/v1.0.1/Dexed-1.0.1-lnx.zip \
        -O /tmp/dexed.zip \
    && mkdir -p /opt/vst3 \
    && unzip -q /tmp/dexed.zip -d /opt/vst3 \
    && rm /tmp/dexed.zip

WORKDIR /workspace

# Writable cache dirs: LAION CLAP loads BERT via Hugging Face; librosa imports
# trigger numba JIT caching. With ``--user uid:gid`` HOME is often ``/`` so the
# default ``/.cache`` raises PermissionError. Point all caches inside /workspace.
ENV HF_HOME=/workspace/hf_hub_cache \
    TRANSFORMERS_CACHE=/workspace/hf_hub_cache/transformers \
    TORCH_HOME=/workspace/torch_hub_cache \
    NUMBA_CACHE_DIR=/workspace/numba_cache

RUN mkdir -p /workspace/hf_hub_cache/transformers /workspace/torch_hub_cache \
    /workspace/numba_cache \
 && chmod -R 1777 /workspace/hf_hub_cache /workspace/torch_hub_cache /workspace/numba_cache

# Python dependencies: PyTorch with bundled CUDA 12.4 runtime, then the rest.
# uv (Rust) resolves + installs far faster than pip (parallel downloads/installs);
# ``uv pip install --system`` is the drop-in equivalent of pip's
# ``--break-system-packages``. laion-clap is installed last with ``--no-deps``
# because its declared numpy<2 constraint poisons the resolver on Py3.12.
RUN pip install --no-cache-dir --break-system-packages uv
COPY requirements.txt .
RUN uv pip install --system --break-system-packages --no-cache \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    && uv pip install --system --break-system-packages --no-cache \
        --only-binary=numpy,scipy,scikit-learn,pandas,statsmodels \
        -r requirements.txt \
    && uv pip install --system --break-system-packages --no-cache "laion-clap>=1.1.6" --no-deps

# Code + static assets (lib/, checkpoints/). configs/, data/, and results/ are
# .dockerignore'd and must be bind-mounted at runtime — editing a config on the
# host therefore never requires an image rebuild:
#   -v "$(pwd)/configs:/workspace/configs"
#   -v "$(pwd)/data:/workspace/data"
#   -v "$(pwd)/results:/workspace/results"
COPY . .
# Editable install of the qdexplore package (no deps: those come from requirements.txt
# above) so scripts/*.py can import it from any working directory.
RUN uv pip install --system --break-system-packages --no-cache --no-deps -e .

ENV DEXED_PATH=/opt/vst3/Dexed.vst3
ENV PROJECT_ROOT=/workspace
ENV PYTHONUNBUFFERED=1

CMD ["python3", "qd_explore.py"]
