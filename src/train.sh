#!/usr/bin/env bash
# =============================================================================
# StarVLA training launcher with pass-through parameter overrides.
#
#   bash src/train.sh -tmux
#
# The script activates the `starVLA` conda env itself -- no need to run
# `conda activate` first (override with CONDA_ENV / CONDA_SH).
#
# Only the flags you pass override the YAML; everything else comes from
# CONFIG_YAML. Any unrecognised `--a.b.c value` is forwarded verbatim to
# train_starvla.py, which merges it via OmegaConf.from_dotlist.
#
# Run `bash src/train.sh --help` for the full flag list.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# --- defaults (mirror examples/piper/train_files/starvla_piper_charger.yaml) --
CONFIG_YAML="./examples/piper/train_files/starvla_piper_charger.yaml"
RUN_ID=""
GPU_IDS="0"                 # Ascend NPU: single card (this box has 8x 910ProA)
NUM_PROCESSES=""            # derived from GPU_IDS unless set explicitly
DEFAULT_ACCUM=8             # 8 x yaml batch 8 = effective 64; drop batch if 32GB HBM OOMs
WANDB_MODE_OVERRIDE=""
DRY_RUN=0
TMUX_MODE=0                 # -tmux: launch inside a detached session named after run_id
EXTRA_ARGS=()

OVERRIDES=()                # collected `--a.b.c=value` pairs
ACCEL_EXTRA=()              # args that must go to `accelerate launch`, not the cfg

# Tracked separately so the run_id can be auto-generated (see src/README.md).
CLI_LR=""; CLI_BATCH=""; CLI_ACCUM=""; CLI_STEPS=""; CLI_WARMUP=""
RUN_TAG=""                  # -tag: suffix for the auto-built run_id
WANDB_NAME_SHOWN=""         # only set by -wandb_name; otherwise the run_id is used
PROJECT="${PROJECT:-starVLA}"
TASK="${TASK:-pi}"

# The script activates conda itself, so the caller does not have to.
CONDA_ENV="${CONDA_ENV:-PyTorch-2.1.0}"
CONDA_SH="${CONDA_SH:-/home/ma-user/anaconda3/etc/profile.d/conda.sh}"

usage() {
  cat <<'EOF'
Usage: bash src/train.sh [KNOBS] [--any.config.key value ...]

Defaults live in examples/piper/train_files/starvla_piper_charger.yaml
plus launcher defaults: NPU 0, batch 8, accum 8 (1x 910ProA; lower batch if OOM).
Daily command = only the knobs you are actually sweeping. See src/README.md.
The conda env is activated by this script; you do not need to do it yourself.

Knobs (pass on the command line)
  -lr FLOAT             action-head LR                         (yaml: 1e-4)
  -batch_size N         per-device batch                       (yaml: 8)
  -accum N              gradient accumulation                  (launcher: 8)
  -steps N              max_train_steps                        (yaml: 15000)
                        also scales warmup to ~3.3% unless -warmup is set
  -gpus LIST            ASCEND_RT_VISIBLE_DEVICES              (default: 0)
  -wandb_mode MODE      online | offline | disabled
  -run_name NAME        run name: tmux session + checkpoint dir + wandb run
                        (omit to auto-build starVLA-pi-lr…-bs…-step…)
                        must match [A-Za-z0-9._-]+ since it is a directory name
  -tag STR              suffix appended to the auto-built run name

wandb naming
  -wandb_name NAME      wandb run name only; decouples it from the dir name
  -wandb_project NAME   wandb project      (yaml: starVLA_Piper)
  -wandb_entity NAME    wandb entity, must be a TEAM not an org
  -wandb_group NAME     wandb group        (yaml: vla-train)
  -tmux                 launch detached in a tmux session named after run_id
                        (required for long runs -- the SSH link here is flaky)
  -dry_run              print the resolved command and exit
  -h, --help            this message

Occasional
  -warmup N             -save_interval N  -eval_interval N  -freeze MODULES
  -lr_vlm FLOAT         -gpus 1,2  -num_processes N  -config PATH

Locked in yaml (do not sweep): framework, action_dim/horizon, data_mix,
action_mode, include_state, freeze_modules, wandb entity/project, optimizer.

Anything else: --trainer.weight_decay 0.01   (OmegaConf passthrough)

Examples
  bash src/train.sh -tmux                                # default recipe, detached
  bash src/train.sh -tmux -lr 5e-5 -steps 30000          # sweep
  bash src/train.sh -wandb_mode offline
EOF
}

die() { echo "error: $*" >&2; exit 2; }

# --- parse ---------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)     usage; exit 0 ;;
    -config)       CONFIG_YAML="$2"; shift 2 ;;
    -run_name|-run_id) RUN_ID="$2"; shift 2 ;;   # -run_id kept as a legacy alias
    -seed)         OVERRIDES+=("seed=$2"); shift 2 ;;
    -gpus)         GPU_IDS="$2"; shift 2 ;;
    -num_processes) NUM_PROCESSES="$2"; shift 2 ;;
    -wandb_project) OVERRIDES+=("wandb_project=$2"); shift 2 ;;
    -wandb_entity)  OVERRIDES+=("wandb_entity=$2"); shift 2 ;;
    -wandb_name)   OVERRIDES+=("wandb_name=$2"); WANDB_NAME_SHOWN="$2"; shift 2 ;;
    -wandb_group)  OVERRIDES+=("wandb_group=$2"); shift 2 ;;
    -wandb_mode)   WANDB_MODE_OVERRIDE="$2"; shift 2 ;;
    -tag)          RUN_TAG="$2"; shift 2 ;;
    -tmux)         TMUX_MODE=1; shift ;;
    -dry_run)      DRY_RUN=1; shift ;;

    -framework)    OVERRIDES+=("framework.name=$2"); shift 2 ;;
    -base_vlm)     OVERRIDES+=("framework.qwenvl.base_vlm=$2"); shift 2 ;;
    -horizon)      OVERRIDES+=("framework.action_model.action_horizon=$2"); shift 2 ;;
    -freeze)       OVERRIDES+=("trainer.freeze_modules=$2"); shift 2 ;;

    -lr)           OVERRIDES+=("trainer.learning_rate.action_model=$2"); CLI_LR="$2"; shift 2 ;;
    -lr_base)      OVERRIDES+=("trainer.learning_rate.base=$2"); shift 2 ;;
    -lr_vlm)       OVERRIDES+=("trainer.learning_rate.qwen_vl_interface=$2"); shift 2 ;;
    -batch_size)   OVERRIDES+=("datasets.vla_data.per_device_batch_size=$2"); CLI_BATCH="$2"; shift 2 ;;
    -accum)        CLI_ACCUM="$2"; shift 2 ;;   # forwarded to accelerate below (not cfg)
    -steps)        OVERRIDES+=("trainer.max_train_steps=$2"); CLI_STEPS="$2"; shift 2 ;;
    -warmup)       OVERRIDES+=("trainer.num_warmup_steps=$2"); CLI_WARMUP="$2"; shift 2 ;;
    -save_interval) OVERRIDES+=("trainer.save_interval=$2"); shift 2 ;;
    -eval_interval) OVERRIDES+=("trainer.eval_interval=$2"); shift 2 ;;
    -scheduler)    OVERRIDES+=("trainer.lr_scheduler_type=$2"); shift 2 ;;

    -data_root)    OVERRIDES+=("datasets.vla_data.data_root_dir=$2"); shift 2 ;;
    -data_mix)     OVERRIDES+=("datasets.vla_data.data_mix=$2"); shift 2 ;;
    -include_state) OVERRIDES+=("datasets.vla_data.include_state=$2"); shift 2 ;;

    --)            shift; EXTRA_ARGS+=("$@"); break ;;
    --*)           # raw passthrough: `--a.b.c value` or `--a.b.c=value`
                   if [[ "$1" == *=* ]]; then EXTRA_ARGS+=("$1"); shift
                   else EXTRA_ARGS+=("$1" "$2"); shift 2; fi ;;
    *)             die "unknown flag: $1   (try --help)" ;;
  esac
done

[[ -f "$CONFIG_YAML" ]] || die "config not found: $CONFIG_YAML"

# --- derive num_processes from the GPU list -------------------------------
if [[ -z "$NUM_PROCESSES" ]]; then
  NUM_PROCESSES=$(awk -F',' '{print NF}' <<<"$GPU_IDS")
fi

# accum lives on accelerate, not in yaml. Always pass it so the default (8)
# actually takes effect instead of accelerate's implicit 1.
ACCUM="${CLI_ACCUM:-$DEFAULT_ACCUM}"
ACCEL_EXTRA+=(--gradient_accumulation_steps "$ACCUM")

# Keep warmup ~3.3% of steps (yaml: 500 / 15000) when the user changes -steps
# but does not pass -warmup. Integer divide; minimum 1.
if [[ -n "$CLI_STEPS" && -z "$CLI_WARMUP" ]]; then
  WARMUP=$(( CLI_STEPS * 500 / 15000 ))
  [[ "$WARMUP" -lt 1 ]] && WARMUP=1
  OVERRIDES+=("trainer.num_warmup_steps=$WARMUP")
fi

# --- derive run_id: <project>-<task>-lr<LR>-bs<EFF>-step<STEPS> ------------
# See src/README.md. Values come from the CLI where given, else from the YAML.
# Plain-text parse on purpose: no dependency on the conda env being active
# (a `python -c "import omegaconf"` probe silently falls back when it isn't,
# and the fallback then silently renames the output directory).
yaml_scalar() {  # $1 = ERE matching the key's line
  grep -m1 -E "$1" "$CONFIG_YAML" 2>/dev/null \
    | sed -E 's/^[^:]*:[[:space:]]*//; s/[[:space:]]*#.*$//; s/^["'"'"']//; s/["'"'"']$//'
}
yaml_nested() {  # $1 = parent key, $2 = child key
  grep -A5 -E "^[[:space:]]*$1:" "$CONFIG_YAML" 2>/dev/null \
    | grep -m1 -E "^[[:space:]]+$2:" \
    | sed -E 's/^[^:]*:[[:space:]]*//; s/[[:space:]]*#.*$//'
}

if [[ -z "$RUN_ID" ]]; then
  LR="${CLI_LR:-$(yaml_nested learning_rate action_model)}"
  BATCH="${CLI_BATCH:-$(yaml_scalar '^[[:space:]]*per_device_batch_size:')}"
  STEPS="${CLI_STEPS:-$(yaml_scalar '^[[:space:]]*max_train_steps:')}"
  [[ -n "$LR" && -n "$BATCH" && -n "$STEPS" ]] \
    || die "could not assemble a run_id from $CONFIG_YAML (lr='$LR' bs='$BATCH' steps='$STEPS'); pass -run_id"
  EFF=$(( BATCH * ACCUM * NUM_PROCESSES ))
  RUN_ID="${PROJECT}-${TASK}-lr${LR}-bs${EFF}-step${STEPS}"
  [[ -n "$RUN_TAG" ]] && RUN_ID="${RUN_ID}-${RUN_TAG}"
elif [[ -n "$RUN_TAG" ]]; then
  die "-tag only applies to the auto-built run name; you also passed -run_name"
fi

# the run name doubles as a directory name -> reject anything filesystem-hostile.
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] \
  || die "-run_name must match [A-Za-z0-9._-]+ (it is also a directory name): '$RUN_ID'"

export ASCEND_RT_VISIBLE_DEVICES="$GPU_IDS"
[[ -n "$WANDB_MODE_OVERRIDE" ]] && export WANDB_MODE="$WANDB_MODE_OVERRIDE"

# HCCL (Ascend NPU collective backend) replaces NCCL on NPU.
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-7200}"

# Reduce NPU allocator fragmentation.
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# Host-side latency hints, kept for parity with work/.persist/env.sh. Hygiene only:
# the 8-card probe showed data_times≈0.001s, so these do NOT move throughput (see
# WORKLOG 2026-09-21). Do NOT set TORCH_HCCL_ZERO_COPY — A2 (910ProA) unsupported.
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"

RUN_ROOT_DIR="./playground/Checkpoints"
OUTPUT_DIR="${RUN_ROOT_DIR}/${RUN_ID}"

# --- build the accelerate command -----------------------------------------
CMD=(accelerate launch
     --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml
     --num_processes "$NUM_PROCESSES")
for a in ${ACCEL_EXTRA+"${ACCEL_EXTRA[@]}"}; do CMD+=("$a"); done
CMD+=(starVLA/training/train_starvla.py
     --config_yaml "$CONFIG_YAML"
     --run_root_dir "$RUN_ROOT_DIR"
     --run_id "$RUN_ID")

for kv in ${OVERRIDES+"${OVERRIDES[@]}"}; do
  CMD+=("--$kv")
done
for a in ${EXTRA_ARGS+"${EXTRA_ARGS[@]}"}; do
  CMD+=("$a")
done

echo "=========================================================="
echo " run_id        : ${RUN_ID}"
echo " output_dir    : ${OUTPUT_DIR}"
echo " NPUs          : ${GPU_IDS}   (num_processes=${NUM_PROCESSES})"
echo " config        : ${CONFIG_YAML}"
echo " wandb run     : ${WANDB_NAME_SHOWN:-${RUN_ID} (= run_id)}"
echo " WANDB_MODE    : ${WANDB_MODE:-<unset: wandb default>}"
echo " overrides     : ${OVERRIDES[*]:-<none>}"
echo "=========================================================="
printf ' %q' "${CMD[@]}"; echo
echo "=========================================================="

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] not launching."
  exit 0
fi

# --- conda: activate the project env ourselves ----------------------------
# Deliberately after the -dry_run exit, so `-dry_run` stays usable without the
# env. `conda activate` is NOT `set -u` safe, so relax -u around it.
if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
  [[ -f "$CONDA_SH" ]] || die "conda profile not found: $CONDA_SH
       activate the env yourself, or set CONDA_SH=/path/to/conda.sh"
  set +u
  # shellcheck source=/dev/null
  source "$CONDA_SH"
  conda activate "$CONDA_ENV" || { set -u; die "failed to activate conda env '$CONDA_ENV'"; }
  set -u
  # Re-export device selection: conda activation may apply its own env config vars
  # on top of ours -- silently undoing -gpus. Re-export after activation.
  export ASCEND_RT_VISIBLE_DEVICES="$GPU_IDS"
  echo "conda env     : ${CONDA_ENV} (activated by this script)"
fi

command -v accelerate >/dev/null \
  || die "'accelerate' still not on PATH after activating '$CONDA_ENV'"

mkdir -p "$OUTPUT_DIR"
cp "$0" "$OUTPUT_DIR/"
cp "$CONFIG_YAML" "$OUTPUT_DIR/"

# --- -tmux: run detached, session named after run_id -----------------------
# Rationale and conventions: see src/README.md section 3. The SSH link to this
# box is unreliable, so anything long-running must outlive the terminal.
if [[ "$TMUX_MODE" == "1" ]]; then
  [[ -n "${TMUX:-}" ]] && die "already inside tmux; drop -tmux (or detach first)"
  command -v tmux >/dev/null || die "-tmux requested but tmux is not installed"

  if tmux has-session -t "=$RUN_ID" 2>/dev/null; then
    die "tmux session '$RUN_ID' already exists — session names must be unique.
       attach to it :  tmux attach -t =$RUN_ID
       or pick another run_id."
  fi

  # A real launcher script (rather than a long `tmux send-keys` line) keeps the
  # command inspectable and re-runnable after a crash.
  LAUNCHER="${OUTPUT_DIR}/_launch.sh"
  LOG="${OUTPUT_DIR}/train.log"
  {
    echo '#!/usr/bin/env bash'
    echo '# Auto-generated by src/train.sh -tmux. Re-runnable by hand.'
    echo 'set -eo pipefail'
    echo '# conda activate is not `set -u` safe; do not add -u here.'
    echo "source '${CONDA_SH}'"
    echo "conda activate '${CONDA_ENV}'"
    echo "cd '${REPO_ROOT}'"
    echo "export ASCEND_RT_VISIBLE_DEVICES='${GPU_IDS}'"
    [[ -n "$WANDB_MODE_OVERRIDE" ]] && echo "export WANDB_MODE='${WANDB_MODE_OVERRIDE}'"
    for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY HF_ENDPOINT \
             PYTORCH_NPU_ALLOC_CONF TASK_QUEUE_ENABLE CPU_AFFINITY_CONF; do
      if [[ -n "${!v+x}" && -n "${!v}" ]]; then
        echo "export $v=$(printf %q "${!v}")"
      fi
    done
    echo "export HCCL_CONNECT_TIMEOUT='${HCCL_CONNECT_TIMEOUT}'"
    echo 'export HCCL_EXEC_TIMEOUT=7200'
    printf '%q ' "${CMD[@]}"
    echo "2>&1 | tee '${LOG}'"
    echo 'echo "EXIT=${PIPESTATUS[0]}"'
  } > "$LAUNCHER"
  chmod +x "$LAUNCHER"

  tmux new-session -d -s "$RUN_ID" -c "$REPO_ROOT" "bash '${LAUNCHER}'"

  echo "✅ 已在 tmux 会话中启动: ${RUN_ID}"
  echo
  echo "   接入   : tmux attach -t =${RUN_ID}"
  echo "   脱离   : Ctrl+B 松开再按 D   (训练继续跑)"
  echo "   看日志 : tail -f ${LOG}"
  echo "   脚本   : ${LAUNCHER}"
  exit 0
fi

exec "${CMD[@]}"
