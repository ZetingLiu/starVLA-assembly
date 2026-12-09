#!/usr/bin/env bash
# =============================================================================
# Smoke test: does the full training pipeline run end-to-end?
#
# GOAL IS "IT RUNS", NOT "IT LEARNS". Runs ~20 optimizer steps so that the whole
# chain is exercised at least once:
#
#   model load -> dataset -> forward -> backward -> optimizer step
#              -> checkpoint save -> wandb log -> graceful exit
#
# Use this BEFORE every real run (especially after touching configs or the
# dataloader). It catches the class of failures that only appear once training
# actually starts, and it does so in minutes instead of after an hour of waiting
# on a big run.
#
# The run_id carries a `smoke` segment so these runs are trivially filterable
# (and deletable) in the wandb UI. See src/README.md for the naming convention.
#
# Usage:
#   bash src/train_smoke.sh                 # 20 steps, wandb online
#   bash src/train_smoke.sh 5               # custom step count
#   WANDB_MODE=offline bash src/train_smoke.sh   # no network needed
#
# src/train.sh activates the conda env, so this works from a bare shell too.
# =============================================================================
set -euo pipefail

STEPS="${1:-20}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Keep smoke runs small so the run_id stays honest about what it is.
BATCH_SIZE="${BATCH_SIZE:-8}"
ACCUM="${ACCUM:-2}"

# <project>-<task>-smoke-lr<LR>-bs<EFF>-step<N>
RUN_ID="starVLA-pi-smoke-lr1e-4-bs$((BATCH_SIZE * ACCUM))-step${STEPS}"

echo "=========================================================="
echo " SMOKE TEST — goal is a clean end-to-end run, not good metrics"
echo " run_id : ${RUN_ID}"
echo " steps  : ${STEPS}   (batch ${BATCH_SIZE} x accum ${ACCUM})"
echo "=========================================================="

bash "${REPO_ROOT}/src/train.sh" \
  -steps "${STEPS}" \
  -save_interval "${STEPS}" \
  -eval_interval "${STEPS}" \
  -batch_size "${BATCH_SIZE}" \
  -accum "${ACCUM}" \
  -run_name "${RUN_ID}"

echo
echo "=========================================================="
echo " ✅ SMOKE TEST PASSED — pipeline ran end-to-end."
echo
echo "    checkpoint: playground/Checkpoints/${RUN_ID}/checkpoints/"
echo "    verify the plot it produces:"
echo "      python examples/piper/eval_files/offline_rollout_compare.py \\"
echo "        --ckpt playground/Checkpoints/${RUN_ID}/checkpoints/steps_${STEPS}_pytorch_model.pt \\"
echo "        --episode 0 --max-steps 50"
echo "=========================================================="
