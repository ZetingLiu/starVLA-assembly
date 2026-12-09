#!/usr/bin/env bash
# Recreate the isolated environment on this host.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_PREFIX="${STARVLA_ENV_PREFIX:-/data/miniconda3/envs/starvla-pro6000}"
CONDA_BIN="${STARVLA_CONDA_BIN:-/data/miniconda3/bin/conda}"
cd "$REPO_ROOT"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  "$CONDA_BIN" create --prefix "$ENV_PREFIX" python=3.10 pip -y
fi
"$ENV_PREFIX/bin/python" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
"$ENV_PREFIX/bin/python" -m pip install -r requirements-pro6000.txt
PYTORCH3D_FORCE_NO_CUDA=1 MAX_JOBS=4 "$ENV_PREFIX/bin/python" -m pip install https://github.com/facebookresearch/pytorch3d/archive/refs/tags/v0.7.6.tar.gz --no-build-isolation --no-deps
# Optional distributed engine; the CUDA launcher uses native Accelerate/DDP.
DS_BUILD_OPS=0 "$ENV_PREFIX/bin/python" -m pip install deepspeed==0.16.9 --no-build-isolation
"$ENV_PREFIX/bin/python" -m pip install --target "$ENV_PREFIX/runtime/nccl" --no-deps nvidia-nccl-cu12==2.31.2
"$ENV_PREFIX/bin/python" -m pip install -e . --no-deps
"$ENV_PREFIX/bin/python" -m pip check
