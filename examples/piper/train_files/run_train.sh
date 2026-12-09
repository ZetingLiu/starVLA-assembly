#!/usr/bin/env bash
# StarVLA training launcher for the piper charger pick-place dataset (QwenPI_v3).
#
# On Ascend NPU. For knobs / tmux / auto run names, prefer:
#   bash src/train.sh -tmux
#
# Usage:
#   bash examples/piper/train_files/run_train.sh
#   GPU_IDS=0 NUM_PROCESSES=1 bash examples/piper/train_files/run_train.sh
#   WANDB_MODE=offline bash examples/piper/train_files/run_train.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# Hardware (Ascend 910ProA)
# ---------------------------------------------------------------------------
GPU_IDS="${GPU_IDS:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

export ASCEND_RT_VISIBLE_DEVICES="${GPU_IDS}"
unset CUDA_VISIBLE_DEVICES || true

# ---------------------------------------------------------------------------
# HCCL (NPU collective backend; NCCL env vars are ignored on Ascend)
# ---------------------------------------------------------------------------
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-7200}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG_YAML=./examples/piper/train_files/starvla_piper_charger.yaml
run_root_dir=./playground/Checkpoints
run_id=piper_charger_qwenpi_v3

export WANDB_MODE="${WANDB_MODE:-online}"

output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"
cp "${CONFIG_YAML}" "${output_dir}/"

echo "=========================================================="
echo " run_id        : ${run_id}"
echo " NPUs          : ${GPU_IDS}  (num_processes=${NUM_PROCESSES})"
echo " WANDB_MODE    : ${WANDB_MODE}"
echo " output_dir    : ${output_dir}"
echo " (prefer src/train.sh -tmux for long runs)"
echo "=========================================================="

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${NUM_PROCESSES}" \
  starVLA/training/train_starvla.py \
  --config_yaml "${CONFIG_YAML}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
