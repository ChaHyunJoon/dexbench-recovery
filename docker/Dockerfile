# syntax=docker/dockerfile:1.7
#
# Manifold policy image: GR00T N1.7 DexBench (unchanged) + the failure-recovery wrapper.
#
# Manifold pulls this image, starts it on its own GPU, and waits up to 10 minutes for
# a server on port 8000. serve.py is that server (manifold.serve on the address in
# MANIFOLD_SERVER_URL). Nothing is downloaded at runtime: the platform gives the
# container no credentials, and Cosmos-Reason2-2B is a gated repository.
#
# Built by .github/workflows/build-image.yml. Any x86_64 Docker host works too:
#   HF_TOKEN=hf_... docker buildx build --platform linux/amd64 -f docker/Dockerfile \
#     --secret id=hf_token,env=HF_TOKEN --build-arg RECOVERY=1 -t <image>:<tag> .
#
# Layers go from rarely changed (system, GR00T env, weights) to often changed
# (wrapper code), so editing the wrapper rebuilds only the last small layers.

# Same base as NVIDIA/Isaac-GR00T's own docker/Dockerfile at the commit below, pinned by digest.
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04@sha256:9a8fffc32a955361aa66d754e7a0cda2513052eaf5aaf8f3ba69b80578d1c6a9

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda

# 1. System packages. bash is required by Manifold's readiness probe.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl git build-essential ffmpeg \
      python3.12 python3.12-venv python3.12-dev \
 && rm -rf /var/lib/apt/lists/* \
 && curl -LsSf https://astral.sh/uv/0.8.14/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# 2. GR00T inference code at a pinned commit, with its locked dependencies (Python 3.12,
#    torch 2.9, transformers 4.57.3). Its source is not modified.
#    This is the commit the CSI-Dex checkpoint was trained with (its README: official
#    Isaac-GR00T trainer, commit 708617f). Older GR00T code, e.g. RLWRLD's fork at 0acbcf9,
#    cannot load that checkpoint's processor (unknown `strict_action_padding_mask`).
#    LFS files are skipped: the only one uv's lock refers to is an aarch64-only wheel.
ARG GR00T_REPO=https://github.com/NVIDIA/Isaac-GR00T.git
ARG GR00T_COMMIT=708617f5716c63fc0a327391492ea2b91977ae90
WORKDIR /opt/gr00t
RUN git init -q . \
 && git remote add origin "${GR00T_REPO}" \
 && GIT_LFS_SKIP_SMUDGE=1 git fetch -q --depth 1 origin "${GR00T_COMMIT}" \
 && git checkout -q FETCH_HEAD \
 && UV_PYTHON=python3.12 UV_PREVIEW=1 UV_HTTP_TIMEOUT=300 uv sync --frozen --no-install-project --no-cache \
 && uv pip install --no-cache --python /opt/gr00t/.venv/bin/python -e . --no-deps
ENV PATH="/opt/gr00t/.venv/bin:${PATH}" \
    VIRTUAL_ENV=/opt/gr00t/.venv

# 3. manifold-sdk at the commit the wrapper was tested with. numpy stays at GR00T's pin.
ARG MANIFOLD_SDK_COMMIT=0cd216b85eae8761645c632507871be926726a2a
RUN uv pip install --no-cache --python /opt/gr00t/.venv/bin/python \
      "numpy==1.26.4" \
      "manifold-sdk @ https://github.com/bifrostai/manifold-sdk/archive/${MANIFOLD_SDK_COMMIT}.tar.gz"

# 4. Weights, one layer per repository (each layer stays under ghcr's 10 GB limit).
#    HF_HOME is not under /opt/manifold/cache: the platform mounts a host directory
#    there, which would hide anything baked into the image at that path.
ENV HF_HOME=/opt/hf
COPY docker/fetch_weights.py /opt/fetch_weights.py

# 4a. Cosmos-Reason2-2B (gated; ~4.9 GB). GR00T builds its backbone and processor
#     from it by repo name, so it goes into the HF cache with refs/main written.
ARG COSMOS_REVISION=9ce19a195e423419c349abfc86fd07178b230561
RUN --mount=type=secret,id=hf_token,required=true \
    HF_TOKEN="$(cat /run/secrets/hf_token)" \
    python /opt/fetch_weights.py nvidia/Cosmos-Reason2-2B --revision "${COSMOS_REVISION}" --as-main

# 4b. The DexBench GR00T checkpoint (~6.9 GB), into a plain directory.
ARG GROOT_CKPT_REPO=CSI-Dex/groot-n17-dexbench-multitask
ARG GROOT_CKPT_REVISION=4b8ad0ed1e477126acbb10aed523b3529e58a037
RUN python /opt/fetch_weights.py "${GROOT_CKPT_REPO}" --revision "${GROOT_CKPT_REVISION}" \
      --local-dir /opt/models/groot \
      --include "*.json" "*.safetensors" "training/dexbench_config.py" "dataset_meta/*" "experiment_cfg/*"

# From here on nothing may reach the network.
# GROOT_PATCH_MISTRAL is GR00T's own switch: transformers 4.57 asks the Hub whether a
# tokenizer is Mistral-based even for a local one, which can fail or hang offline.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GROOT_PATCH_MISTRAL=1

# 5. The wrapper (this repository). Only what serving and the self-check import.
WORKDIR /app
COPY config.py serve.py winshim.py ./
COPY recovery/ ./recovery/
COPY tools/selfcheck.py ./tools/selfcheck.py
COPY docs/dexbench-lite-0.1.6.spec.json ./docs/

ENV PYTHONPATH=/app \
    MANIFOLD_SERVER_URL=tcp:0.0.0.0:8000 \
    BASE_POLICY=groot \
    GROOT_MODEL_PATH=/opt/models/groot \
    GROOT_DEVICE=cuda:0 \
    LOG_DIR=/tmp/recovery-logs \
    EXECUTION_STEPS=16
EXPOSE 8000

# Fill for the checkpoint's wrist cameras, which DexBench does not render. 0.1.0
# used black frames and scored 0/80; from 0.1.1 they repeat the left head camera.
ENV GROOT_MISSING_CAMERA=copy:head_left

# 6. Last layer: the only difference between the -base and -rec tags.
ARG RECOVERY=1
ENV RECOVERY=${RECOVERY}

CMD ["python", "serve.py"]
