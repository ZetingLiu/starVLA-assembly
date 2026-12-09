#!/usr/bin/env bash
# =============================================================================
# StarVLA offline evaluation: replay episodes, plot predicted vs ground truth.
#
#   bash src/eval.sh -smoke           # 5 episodes, quick look
#   bash src/eval.sh -num_episodes 20 # wider look
#
# Wraps examples/piper/eval_files/offline_rollout_compare.py the same way
# src/train.sh wraps training: only the flags you pass override the defaults,
# run in tmux when asked, dry-run on demand. See src/README.md for conventions.
#
# Outputs are keyed by (run, step) -- figures/metrics land in
#   results/offline_rollout/<run_id>/step<N>/
# and the tmux session is named `eval-<run_id>-step<N>`, so evaluating several
# checkpoints of ONE run does not overwrite or collide with anything.
#
# Runtime: dominated by -stride. stride=1 re-runs the policy at EVERY frame
# (~456 inferences/episode, tens of minutes for 5 episodes) -- that is the
# realistic setting but it is slow. -smoke -stride 8 is the fast first look.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PY_SCRIPT="examples/piper/eval_files/offline_rollout_compare.py"

# The script activates conda itself, so the caller does not have to.
CONDA_ENV="${CONDA_ENV:-PyTorch-2.1.0}"
CONDA_SH="${CONDA_SH:-/home/ma-user/anaconda3/etc/profile.d/conda.sh}"

# --- defaults ---------------------------------------------------------------
CKPT=""
RUN_ID=""                   # alternative to -ckpt: newest ckpt under this run
EPISODES=""                 # e.g. "0,1,2"
NUM_EPISODES=""             # else: first N
STRIDE=1                    # 1 = per-frame closed loop (slowest, most realistic)
MAX_STEPS=""
GPU_IDS="0"
OUTPUT_DIR=""
WANDB_NOTE=""
DRY_RUN=0
TMUX_MODE=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash src/eval.sh [-ckpt PATH | -run_id NAME] [KNOBS]

Replays whole episodes offline and plots PREDICTED (blue) vs GROUND TRUTH (red).
No simulator, no robot. Result is an OPTIMISTIC BOUND -- every step is fed the
ground-truth observation, so errors do not compound (see the script docstring).

Which episodes
  -smoke                5 episodes, stride 8 -- the fast first look
                        (exactly: -episodes 0,1,2,3,4 -stride 8)
  -episodes LIST        explicit list, e.g. "0,7,42"
  -num_episodes N       episodes 0..N-1
                        (default when none given: single episode 0)

Which checkpoint
  -ckpt PATH            explicit steps_N_pytorch_model.pt
  -run_id NAME          newest checkpoint under playground/Checkpoints/NAME/
  -step N               with -run_id: pick exactly steps_N (default: newest)

How to run it
  -stride K             1 = re-predict every frame (default, slow, realistic)
                        K = re-predict every K frames (chunked open loop, faster)
                        0 = predict once at t=0 (fastest, only covers first chunk)
  -max_steps N          truncate episodes (debugging)
  -gpus LIST            ASCEND_RT_VISIBLE_DEVICES              (default: 0)
  -output_dir PATH      where figures/metrics land
  -tmux                 run detached in a tmux session (recommended: this is slow)
  -dry_run              validate the data path only; no model, no inference
  -h, --help            this message

Anything else: --stride 4 --max-steps 200   (passed straight to the python CLI)

Examples
  bash src/eval.sh -smoke -run_id starVLA-pi-lr1e-4-bs64-step15000
  bash src/eval.sh -ckpt playground/Checkpoints/<run>/checkpoints/steps_10000_pytorch_model.pt \
                   -num_episodes 10 -stride 1 -tmux
  bash src/eval.sh -dry_run          # sanity-check the data path, no ckpt needed
EOF
}

die() { echo "error: $*" >&2; exit 2; }

# --- parse ---------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)      usage; exit 0 ;;
    -ckpt)          CKPT="$2"; shift 2 ;;
    -run_id)        RUN_ID="$2"; shift 2 ;;
    -step)          PICK_STEP="$2"; shift 2 ;;
    -episodes)      EPISODES="$2"; shift 2 ;;
    -num_episodes)  NUM_EPISODES="$2"; shift 2 ;;
    -stride)        STRIDE="$2"; shift 2 ;;
    -max_steps)     MAX_STEPS="$2"; shift 2 ;;
    -gpus)          GPU_IDS="$2"; shift 2 ;;
    -output_dir)    OUTPUT_DIR="$2"; shift 2 ;;
    -tmux)          TMUX_MODE=1; shift ;;
    -dry_run)       DRY_RUN=1; shift ;;
    -smoke)         # the fast first look: 5 episodes, chunked open loop
                    EPISODES="0,1,2,3,4"; STRIDE=8; shift ;;
    --)             shift; EXTRA_ARGS+=("$@"); break ;;
    --*)            if [[ "$1" == *=* ]]; then EXTRA_ARGS+=("$1"); shift
                    else EXTRA_ARGS+=("$1" "$2"); shift 2; fi ;;
    *)              die "unknown flag: $1   (try --help)" ;;
  esac
done

[[ -f "$PY_SCRIPT" ]] || die "python entrypoint not found: $PY_SCRIPT"

# --- conda: activate the project env ourselves ----------------------------
# `conda activate` is NOT `set -u` safe, so relax -u around it.
if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
  [[ -f "$CONDA_SH" ]] || die "conda profile not found: $CONDA_SH
       activate the env yourself, or set CONDA_SH=/path/to/conda.sh"
  set +u
  # shellcheck source=/dev/null
  source "$CONDA_SH"
  conda activate "$CONDA_ENV" || { set -u; die "failed to activate conda env '$CONDA_ENV'"; }
  set -u
fi
command -v python >/dev/null || die "'python' not on PATH even after activating '$CONDA_ENV'"

# --- resolve the checkpoint ------------------------------------------------
if [[ -z "$CKPT" && -n "$RUN_ID" ]]; then
  CKPT_DIR="playground/Checkpoints/${RUN_ID}/checkpoints"
  [[ -d "$CKPT_DIR" ]] || die "no checkpoints at ${CKPT_DIR}
       available runs:"$'\n'"$(ls -1 playground/Checkpoints 2>/dev/null | sed 's/^/         /')"

  if [[ -n "${PICK_STEP:-}" ]]; then
    CKPT="${CKPT_DIR}/steps_${PICK_STEP}_pytorch_model.pt"
    [[ -f "$CKPT" ]] || die "no such checkpoint: ${CKPT}"
  else
    # newest by step number (NOT by mtime -- a re-run can touch old files)
    CKPT=$(ls -1 "${CKPT_DIR}"/steps_*_pytorch_model.pt 2>/dev/null \
           | sed -E 's|.*/steps_([0-9]+)_pytorch_model\.pt|\1 &|' \
           | sort -k1,1n | tail -1 | cut -d' ' -f2-)
    [[ -n "$CKPT" ]] || die "no steps_*_pytorch_model.pt under ${CKPT_DIR}"
  fi
  echo "resolved newest checkpoint: ${CKPT}"
fi

# --- assemble the python command -------------------------------------------
CMD=(python "$PY_SCRIPT")
[[ -n "$CKPT" ]]         && CMD+=(--ckpt "$CKPT")
[[ -n "$EPISODES" ]]     && CMD+=(--episodes "$EPISODES")
[[ -n "$NUM_EPISODES" ]] && CMD+=(--num-episodes "$NUM_EPISODES")
[[ -n "$MAX_STEPS" ]]    && CMD+=(--max-steps "$MAX_STEPS")
[[ -n "$OUTPUT_DIR" ]]   && CMD+=(--output-dir "$OUTPUT_DIR")
CMD+=(--stride "$STRIDE")
# NOTE: unlike src/train.sh (where -dry_run just prints the command), here we
# forward --dry-run to python. The expensive part of eval is inference, so
# "dry run" is most useful as "validate the data path, load no model" -- which
# is exactly what the python --dry-run does.
[[ "$DRY_RUN" == "1" ]] && CMD+=(--dry-run)
for a in ${EXTRA_ARGS+"${EXTRA_ARGS[@]}"}; do CMD+=("$a"); done

# --- what will this actually cost? -----------------------------------------
if [[ -n "$EPISODES" ]]; then HOW_MANY=$(awk -F',' '{print NF}' <<<"$EPISODES")
elif [[ -n "$NUM_EPISODES" ]]; then HOW_MANY="$NUM_EPISODES"
else HOW_MANY=1; fi

if [[ "$STRIDE" == "0" ]]; then
  NOTE="1 inference/episode (open loop, covers only the first chunk)"
elif [[ "$STRIDE" == "1" ]]; then
  NOTE="~456 inferences/episode -- SLOW (tens of minutes for 5 episodes)"
else
  NOTE="~$((456 / STRIDE)) inferences/episode (chunked open loop)"
fi

echo "=========================================================="
echo " ckpt       : ${CKPT:-<none: dry-run/self-test only>}"
echo " episodes   : ${HOW_MANY}   ${EPISODES:-${NUM_EPISODES:-0}}"
echo " stride     : ${STRIDE}   -> ${NOTE}"
echo " NPUs       : ${GPU_IDS}"
echo "=========================================================="
printf ' %q' "${CMD[@]}"; echo
echo "=========================================================="

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] validating the data path (no model, no inference)..."
fi

export ASCEND_RT_VISIBLE_DEVICES="$GPU_IDS"

# Reduce NPU allocator fragmentation on the 32GB 910ProA HBM.
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# Host-side latency hints, kept for parity with work/.persist/env.sh. Hygiene only
# (see WORKLOG 2026-09-21); do NOT set TORCH_HCCL_ZERO_COPY — A2 unsupported.
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"

# --- -tmux: run detached ----------------------------------------------------
if [[ "$TMUX_MODE" == "1" && "$DRY_RUN" != "1" ]]; then
  command -v tmux >/dev/null || die "-tmux requested but tmux is not installed"
  # Session name: eval-<run_id>-step<N>.  The STEP must be part of the name --
  # 5000 and 10000 are different checkpoints of the SAME run, so a run-only
  # name makes the second `-tmux` launch collide with the first.
  SESSION="eval-$(basename "$(dirname "$(dirname "$CKPT")")")"
  CKPT_STEP=$(sed -nE 's/.*steps?_([0-9]+).*/\1/p' <<<"$(basename "${CKPT:-}")")
  if [[ -n "$CKPT_STEP" ]]; then
    SESSION="${SESSION}-step$((10#$CKPT_STEP))"   # 10# strips leading zeros, matching ckpt_tag()
  fi
  if [[ -z "$CKPT" ]]; then
    SESSION="eval-dryrun-$(date +%H%M%S)"
  fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    die "tmux session '$SESSION' already exists.
       attach : tmux attach -t $SESSION
       or kill : tmux kill-session -t $SESSION"
  fi
  LOG_DIR="${OUTPUT_DIR:-results/offline_rollout}"
  mkdir -p "$LOG_DIR"
  LOG="${LOG_DIR%/}/${SESSION}.log"

  LAUNCHER="${LOG_DIR%/}/_$(basename "$SESSION").sh"
  {
    echo '#!/usr/bin/env bash'
    echo '# Auto-generated by src/eval.sh -tmux. Re-runnable by hand.'
    echo 'set -uo pipefail'
    echo '# conda activate is not `set -u` safe; do not add -u here.'
    echo "source '${CONDA_SH}'"
    echo "conda activate '${CONDA_ENV}'"
    echo "cd '${REPO_ROOT}'"
    # Re-export AFTER activation: the env carries `conda env config vars set
    echo "export ASCEND_RT_VISIBLE_DEVICES='${GPU_IDS}'"
    echo "export PYTORCH_NPU_ALLOC_CONF='${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}'"
    echo "export TASK_QUEUE_ENABLE='${TASK_QUEUE_ENABLE:-2}'"
    echo "export CPU_AFFINITY_CONF='${CPU_AFFINITY_CONF:-1}'"
    printf '%q ' "${CMD[@]}"
    echo "2>&1 | tee '${LOG}'"
    echo 'echo "EXIT=${PIPESTATUS[0]}"'
  } > "$LAUNCHER"
  chmod +x "$LAUNCHER"

  tmux new-session -d -s "$SESSION" -c "$REPO_ROOT" "bash '${LAUNCHER}'"
  echo "✅ 已在 tmux 会话中启动: ${SESSION}"
  echo
  echo "   接入   : tmux attach -t ${SESSION}"
  echo "   脱离   : Ctrl+B 松开再按 D"
  echo "   看日志 : tail -f ${LOG}"
  exit 0
fi

exec "${CMD[@]}"
