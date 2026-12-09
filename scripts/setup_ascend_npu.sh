#!/usr/bin/env bash
# One-shot Ascend NPU setup for starVLA on ModelArts / Huawei 910.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

echo "==> Activating conda env: ${ENV_NAME:-PyTorch-2.1.0}"
source /home/ma-user/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-PyTorch-2.1.0}"

echo "==> Installing NPU-adapted requirements"
pip install -r requirements-ascend-npu.txt
pip install -e .

echo "==> Installing torch 2.1 pytree shim (sitecustomize.py)"
# transformers 4.57 uses torch>=2.2's register_pytree_node; torch 2.1 lacks it.
# This shim must live in the env's site-packages so Python auto-loads it at startup.
SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
cp scripts/sitecustomize.py "${SITE_PACKAGES}/sitecustomize.py"

echo "==> Creating playground directories"
mkdir -p playground/{Datasets,Pretrained_models,Checkpoints}

echo "==> Verifying NPU + starVLA"
python scripts/verify_ascend_setup.py

cat <<'EOF'

Setup complete. Next steps (Piper charger on this box):

1) Data and VLM are already under playground/ (PIPER_DATA, Qwen3-VL-4B-Instruct).

2) Smoke test (must produce a checkpoint file):
   WANDB_MODE=offline bash src/train_smoke.sh 2

3) Real training (tmux, survives SSH drop):
   bash src/train.sh -tmux

EOF
