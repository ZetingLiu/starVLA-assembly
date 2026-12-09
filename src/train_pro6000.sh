#!/usr/bin/env bash
# CUDA / Blackwell launcher. Pass config overrides as --a.b.c value.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source scripts/pro6000/env.sh
CONFIG=examples/piper/train_files/starvla_piper_pro6000_lora.yaml
GPU_IDS="6,7"
ACCUM=1
RUN_ID=""
DRY_RUN=0
TMUX_MODE=0
ENTRYPOINT=starVLA/training/train_starvla.py
OVERRIDES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      cat <<'HELP'
Usage: bash src/train_pro6000.sh [OPTIONS] [--config.key value ...]
  -gpus LIST        physical CUDA GPU indices (default: 6,7)
  -config PATH     training YAML (default: Piper QwenPI_v3 LoRA)
  -lr_am FLOAT     action-model / flow-matching LR (alias: -lr_fm, -lr_actionmodel)
  -lr_vlm FLOAT    VLM LoRA adapter LR; original VLM weights remain frozen
  -lr_proj FLOAT   VL-to-action projector LR
  -lr FLOAT        legacy alias for -lr_am
  -batch_size N    per-GPU batch size
  -accum N         gradient accumulation steps (default: 1)
  -steps N         optimizer steps; use -warmup for short smoke runs
  -warmup N        warmup steps
  -save_interval N checkpoint interval
  -eval_interval N evaluation interval
  -run_name NAME   checkpoint directory name (default: timestamp)
  -wandb_mode MODE online | offline | disabled (default: offline)
  -tmux            launch detached; session name follows run_name
  -smoke           record losses and peak memory using the production trainer
  -dry_run         print command without starting training
All --dotted.key value / --dotted.key=value arguments pass to the trainer.
HELP
      exit 0 ;;
    -gpus) GPU_IDS="$2"; shift 2 ;;
    -config) CONFIG="$2"; shift 2 ;;
    -accum) ACCUM="$2"; shift 2 ;;
    -lr|-lr_am|-lr_fm|-lr_actionmodel) OVERRIDES+=(--trainer.learning_rate.action_model "$2"); shift 2 ;;
    -lr_vlm) OVERRIDES+=(--trainer.learning_rate.qwen_vl_interface "$2"); shift 2 ;;
    -lr_proj) OVERRIDES+=(--trainer.learning_rate.project_layers "$2"); shift 2 ;;
    -save_interval) OVERRIDES+=(--trainer.save_interval "$2"); shift 2 ;;
    -eval_interval) OVERRIDES+=(--trainer.eval_interval "$2"); shift 2 ;;
    -tmux) TMUX_MODE=1; shift ;;
    -batch_size) OVERRIDES+=(--datasets.vla_data.per_device_batch_size "$2"); shift 2 ;;
    -steps) OVERRIDES+=(--trainer.max_train_steps "$2"); shift 2 ;;
    -warmup) OVERRIDES+=(--trainer.num_warmup_steps "$2"); shift 2 ;;
    -run_name) RUN_ID="$2"; shift 2 ;;
    -wandb_mode) export WANDB_MODE="$2"; shift 2 ;;
    -dry_run) DRY_RUN=1; shift ;;
    -smoke) ENTRYPOINT=scripts/pro6000/smoke_train.py; shift ;;
    --*)
      if [[ "$1" == *=* ]]; then OVERRIDES+=("$1"); shift
      else OVERRIDES+=("$1" "$2"); shift 2; fi ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 2; }
[[ "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Invalid CUDA GPU list' >&2; exit 2; }
[[ "$ACCUM" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid accumulation steps' >&2; exit 2; }
RUN_ID="${RUN_ID:-pro6000-qwenpi-lora-$(date +%Y%m%d-%H%M%S)}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo 'Invalid run name' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
# Accelerate 1.5.2 forwards its accumulation CLI flag to DeepSpeed only.
# Native Accelerate reads this environment variable in Accelerator.__init__.
export ACCELERATE_GRADIENT_ACCUMULATION_STEPS="$ACCUM"
export WANDB_MODE="${WANDB_MODE:-offline}"
NUM_PROCESSES="$(awk -F, '{print NF}' <<<"$GPU_IDS")"
CMD=(accelerate launch --config_file scripts/pro6000/accelerate.yaml
  --num_processes "$NUM_PROCESSES" --gradient_accumulation_steps "$ACCUM")
if [[ "$NUM_PROCESSES" -gt 1 ]]; then CMD+=(--multi_gpu); fi
CMD+=("$ENTRYPOINT" --config_yaml "$CONFIG"
  --run_id "$RUN_ID" --run_root_dir playground/Checkpoints "${OVERRIDES[@]}")
printf 'CUDA_VISIBLE_DEVICES=%q WANDB_MODE=%q ACCELERATE_GRADIENT_ACCUMULATION_STEPS=%q ' "$CUDA_VISIBLE_DEVICES" "$WANDB_MODE" "$ACCUM"
printf '%q ' "${CMD[@]}"
printf '\n'
if [[ "$DRY_RUN" == 1 ]]; then exit 0; fi
if [[ "$TMUX_MODE" == 1 ]]; then
  command -v tmux >/dev/null || { echo 'tmux is not installed' >&2; exit 2; }
  SESSION_NAME="${RUN_ID//./_}"
  if tmux has-session -t "=$SESSION_NAME" 2>/dev/null; then
    echo "tmux session already exists: $SESSION_NAME" >&2
    exit 2
  fi
  OUTPUT_DIR="$REPO_ROOT/playground/Checkpoints/$RUN_ID"
  mkdir -p "$OUTPUT_DIR"
  LAUNCHER="$OUTPUT_DIR/_launch.sh"
  LOG="$OUTPUT_DIR/train.log"
  {
    printf '#!/usr/bin/env bash\nset -euo pipefail\n'
    printf 'cd %q\n' "$REPO_ROOT"
    printf 'export STARVLA_ENV_PREFIX=%q\n' "$CONDA_PREFIX"
    printf 'source %q\n' "$REPO_ROOT/scripts/pro6000/env.sh"
    printf 'export CUDA_VISIBLE_DEVICES=%q\n' "$GPU_IDS"
    printf 'export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=%q\n' "$ACCUM"
    printf 'export WANDB_MODE=%q\n' "$WANDB_MODE"
    printf 'export STARVLA_DISABLE_DEEPSPEED=%q\n' "$STARVLA_DISABLE_DEEPSPEED"
    printf 'set +e\n'
    printf '%q ' "${CMD[@]}"
    printf '2>&1 | tee %q\n' "$LOG"
    printf '%s\n' 'status=${PIPESTATUS[0]}'
    printf 'printf "Training exit status: %%s\\n" "$status" | tee -a %q\n' "$LOG"
    printf '%s\n' 'exit "$status"'
  } > "$LAUNCHER"
  bash -n "$LAUNCHER"
  cp "$REPO_ROOT/src/train_pro6000.sh" "$OUTPUT_DIR/"
  cp "$CONFIG" "$OUTPUT_DIR/"
  tmux new-session -d -s "$SESSION_NAME" -c "$REPO_ROOT" "bash $(printf '%q' "$LAUNCHER")"
  printf 'Started tmux session: %s\nLog: %s\ntmux attach -t %q\n' "$SESSION_NAME" "$LOG" "$SESSION_NAME"
  exit 0
fi
exec "${CMD[@]}"
