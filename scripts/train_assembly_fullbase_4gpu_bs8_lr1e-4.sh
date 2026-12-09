#!/usr/bin/env bash
# Assembly 的 tmux + W&B online 启动器；脚本默认值须与已选配方保持一致。
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=/home/hello/miniforge3/envs/starVLA/bin/python
CONFIG="$ROOT/benchmarks/assembly/full4-descent/recipe-bs8.yaml"
GPUS=4,5,6,7
BATCH_SIZE=8
GA=1
ACTION_CHUNK=
LR=1e-4
VLM_LR=2e-6
PROJECT_LR=1e-5
CHECKPOINT_COUNT=4
MAX_STEPS=24000
WARMUP_STEPS=1000
EVAL_EVERY=500
LOG_EVERY=10
NUM_WORKERS=2
GRADIENT_CHECKPOINTING=true
NCCL_PROTOCOL=ll
DEEPSPEED_CONFIG=
CUDA_ALLOCATOR=inherit
SEED=42
RUN_NAME=
RUN_ROOT=/data/zetingliu_6000d/checkpoints/starvla_assembly
WANDB_PROJECT=starVLA_Assembly
WANDB_ENTITY=zetliu2001-qingdao-university
WANDB_PROXY=${ASSEMBLY_WANDB_PROXY:-http://127.0.0.1:7898}
DATA_ROOT=/data/zetingliu_6000d/datasets/assembly_stream30_joints27
MODEL_PATH=/data/vla/starVLA/base_model/Qwen3-VL-4B-Instruct
DRY_RUN=0
KEY_FILE=/data/zetingliu_6000d/.wandb_api_key
help_text() {
  cat <<'HELP'
用法：train_assembly_fullbase_4gpu_bs8_lr1e-4.sh [参数]
默认：GPU 4,5,6,7，每卡 batch=8，GA=1，全局有效 batch=32；从基座全量微调，ZeRO-2/BF16。
动作模型 lr=1e-4，VLM lr=2e-6，投影层 lr=1e-5；更改 batch 不自动缩放 lr。
步数、保存和评估间隔均按优化器更新计数。精度遵循配置，默认 bf16。
  --gpus 4,5,6,7                   物理 GPU 编号，禁止重复
  --batch_size 8                  每卡 micro batch
  --gradient_accumulation_steps 1  梯度累积次数
  --action_chunk N                每个样本的连续动作帧数；省略时读取配置（内置配方为16）
  --lr 1e-4                       动作模型学习率
  --vlm_lr 2e-6                   全量 VLM 学习率
  --project_lr 1e-5               投影层学习率
  --checkpoint_count 4            整轮只生成3或4份权重；默认4，包含最后一步
  --max_steps 24000               总优化器更新数；别名 --steps
  --warmup_steps 1000             warmup 更新数
  --eval_every 500                验证间隔，必须大于 0
  --log_every 10                  日志间隔，必须大于 0
  --num_workers 2                 每卡 DataLoader worker 数，可为 0
  --gradient_checkpointing true   true/false，是否对 VLM 使用梯度检查点
  --nccl_proto ll                 ll/auto；auto清除继承的NCCL_PROTO，由NCCL选择
  --deepspeed_config PATH         可选ZeRO-2 JSON；省略时保留原生配置
  --cuda_allocator inherit        inherit/default；default在worker清除分配器环境覆盖
  --seed 42                       随机种子
  --run_name NAME                 tmux/W&B/输出目录共同名称
  --wandb_project starVLA_Assembly
  --wandb_entity zetliu2001-qingdao-university
  --wandb_proxy http://127.0.0.1:7898  本任务专用 W&B 代理，启动前做认证准入
  --data_root PATH                prepared 数据集根目录
  --model_path PATH               本地基础 VLM 路径
  --run_root PATH                 输出根目录
  --config PATH                   基础 YAML 配置
  --dry-run                       只打印配置/命令，不创建任何运行文件或 GPU/W&B 任务
  --help                          显示本帮助
保存完整模型权重，不保存optimizer/scheduler/RNG；默认仅在6000/12000/18000/24000更新保存，共4份；best/final引用已有权重，无额外副本。
不提供 resume：本次新训练不承诺恢复 optimizer/scheduler/RNG。
默认通过 tmux 后台运行并强制 W&B online；W&B 初始化失败由训练入口报错终止。
独立 W&B guard 核对服务端步数，上传线程 fatal 后从原始日志快照补传。
HELP
}
fail() { printf '错误：%s\n' "$*" >&2; exit 2; }
while (($#)); do
  case "$1" in
    --help|-h) help_text; exit 0 ;;
    --dry-run) DRY_RUN=1; shift; continue ;;
  esac
  (($# >= 2)) || fail "参数 $1 缺少值"
  [[ "$2" != --* && -n "$2" ]] || fail "参数 $1 缺少值"
  case "$1" in
    --gpus) GPUS=$2;; --batch_size) BATCH_SIZE=$2;;
    --action_chunk) ACTION_CHUNK=$2;;
    --gradient_accumulation_steps) GA=$2;; --lr) LR=$2;; --vlm_lr) VLM_LR=$2;; --project_lr) PROJECT_LR=$2;; --checkpoint_count) CHECKPOINT_COUNT=$2;;
    --save_total_limit|--save_every) fail "本入口按整轮生成总数保存，请使用 --checkpoint_count 3 或 4";;
    --max_steps|--steps) MAX_STEPS=$2;; --warmup_steps) WARMUP_STEPS=$2;;
    --eval_every) EVAL_EVERY=$2;; --log_every) LOG_EVERY=$2;;
    --num_workers) NUM_WORKERS=$2;; --gradient_checkpointing) GRADIENT_CHECKPOINTING=$2;; --nccl_proto) NCCL_PROTOCOL=$2;; --seed) SEED=$2;; --run_name) RUN_NAME=$2;;
    --deepspeed_config) DEEPSPEED_CONFIG=$2;;
    --cuda_allocator) CUDA_ALLOCATOR=$2;;
    --wandb_project) WANDB_PROJECT=$2;; --wandb_entity) WANDB_ENTITY=$2;; --wandb_proxy) WANDB_PROXY=$2;;
    --data_root) DATA_ROOT=$2;; --model_path) MODEL_PATH=$2;; --run_root) RUN_ROOT=$2;;
    --config) CONFIG=$2;; *) fail "未知参数 $1";;
  esac
  shift 2
done
[[ "$GRADIENT_CHECKPOINTING" == true || "$GRADIENT_CHECKPOINTING" == false ]] || fail 'gradient_checkpointing 仅支持 true 或 false'
[[ -z "$ACTION_CHUNK" || "$ACTION_CHUNK" =~ ^[1-9][0-9]*$ ]] || fail 'action_chunk 必须是正整数'
[[ "$NCCL_PROTOCOL" == ll || "$NCCL_PROTOCOL" == auto ]] || fail 'nccl_proto 只支持 ll 或 auto'
[[ "$CUDA_ALLOCATOR" == inherit || "$CUDA_ALLOCATOR" == default ]] || fail 'cuda_allocator仅支持inherit/default'
[[ -f "$ROOT/scripts/assembly/nccl_protocol.sh" ]] || fail '缺少共享 NCCL 协议入口'
[[ -x "$PYTHON" ]] || fail "缺少 Python 环境 $PYTHON"
if [[ -n "$DEEPSPEED_CONFIG" ]]; then
  [[ "$DEEPSPEED_CONFIG" == /* && -f "$DEEPSPEED_CONFIG" ]] || fail 'deepspeed_config须为存在的绝对路径'
  "$PYTHON" - "$DEEPSPEED_CONFIG" <<'PY' || fail 'deepspeed_config必须为ZeRO-2 JSON，batch与GA须由启动参数填入'
import json,sys
c=json.load(open(sys.argv[1]))
assert c['zero_optimization']['stage']==2
assert all(c[k]=='auto' for k in ('train_batch_size','train_micro_batch_size_per_gpu','gradient_accumulation_steps'))
PY
fi
for variable in BATCH_SIZE GA MAX_STEPS EVAL_EVERY LOG_EVERY CHECKPOINT_COUNT; do
  value=${!variable}
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail "$variable 必须是正整数"
done
for variable in NUM_WORKERS SEED WARMUP_STEPS; do
  value=${!variable}
  [[ "$value" =~ ^(0|[1-9][0-9]*)$ ]] || fail "$variable 必须是非负整数"
done
((CHECKPOINT_COUNT == 3 || CHECKPOINT_COUNT == 4)) || fail 'checkpoint_count 只支持3或4份'
((MAX_STEPS >= CHECKPOINT_COUNT)) || fail 'max_steps 不能小于checkpoint_count'
CHECKPOINT_STEPS="["
for ((checkpoint_index=1; checkpoint_index<=CHECKPOINT_COUNT; checkpoint_index++)); do
  checkpoint_step=$(((MAX_STEPS * checkpoint_index + CHECKPOINT_COUNT - 1) / CHECKPOINT_COUNT))
  ((checkpoint_index == 1)) || CHECKPOINT_STEPS+=","
  CHECKPOINT_STEPS+="$checkpoint_step"
done
CHECKPOINT_STEPS+="]"
SAVE_EVERY=$((MAX_STEPS+1))  # 关闭原生周期保存，训练入口按显式节点保存。
((WARMUP_STEPS < MAX_STEPS)) || fail 'warmup_steps 必须小于 max_steps'
"$PYTHON" - "$LR" "$VLM_LR" "$PROJECT_LR" <<'PY' || fail '学习率必须是有限正数'
import math,sys
for text in sys.argv[1:]:
    value=float(text)
    assert math.isfinite(value) and value > 0
PY
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail 'gpus 必须是逗号分隔的非负整数'
IFS=',' read -r -a GPU_ARRAY <<< "$GPUS"
declare -A SEEN=()
for gpu in "${GPU_ARRAY[@]}"; do
  [[ "$gpu" == 0 || "$gpu" =~ ^[1-9][0-9]*$ ]] || fail "GPU 编号不能有前导零：$gpu"
  [[ ! -v 'SEEN[$gpu]' ]] || fail "GPU 编号重复：$gpu"
  SEEN[$gpu]=1
done
DP=${#GPU_ARRAY[@]}
EFFECTIVE_BATCH=$((BATCH_SIZE * GA * DP))
[[ "$WANDB_PROJECT" =~ ^[A-Za-z0-9_-]+$ ]] || fail 'wandb_project 只能包含字母、数字、下划线和短横线'
[[ "$WANDB_ENTITY" =~ ^[A-Za-z0-9_-]+$ ]] || fail 'wandb_entity 格式非法'
"$PYTHON" - "$WANDB_PROXY" <<'PY' || fail 'wandb_proxy 必须是不含凭据的 HTTP(S) URL'
import sys
from urllib.parse import urlsplit
p = urlsplit(sys.argv[1])
assert p.scheme in ('http', 'https') and p.hostname and p.username is None
PY
if [[ -z "$RUN_NAME" ]]; then
  # tmux 名称不能含小数点，科学计数法中的点只在默认名称里替换。
  RUN_NAME="assembly-fullbase-${DP}gpu-bs${BATCH_SIZE}-ga${GA}${ACTION_CHUNK:+-h${ACTION_CHUNK}}-lr${LR//./p}-$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)"
fi
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]] || fail 'run_name 只能包含字母、数字、下划线和短横线'
[[ "$RUN_ROOT" == /* && "$DATA_ROOT" == /* && "$MODEL_PATH" == /* && "$CONFIG" == /* ]] || fail '路径参数必须是绝对路径'
RUN_DIR="$RUN_ROOT/$RUN_NAME"
# JSON 字符串可作为 OmegaConf dotlist 右值，避免路径空格、冒号等改变解析语义。
json_quote() { "$PYTHON" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"; }
CMD=("$PYTHON" -u -m torch.distributed.run --standalone "--nproc-per-node=$DP"
  "$ROOT/scripts/assembly/train.py" --full-from-base --config "$CONFIG"
  "run_root_dir=$(json_quote "$RUN_ROOT")" "run_id=$(json_quote "$RUN_NAME")"
  "seed=$SEED" "wandb_project=$(json_quote "$WANDB_PROJECT")" "wandb_entity=$(json_quote "$WANDB_ENTITY")"
  "framework.qwenvl.base_vlm=$(json_quote "$MODEL_PATH")"
  "datasets.vla_data.data_root_dir=$(json_quote "$DATA_ROOT")"
  "datasets.vla_data.per_device_batch_size=$BATCH_SIZE" "datasets.vla_data.num_workers=$NUM_WORKERS"
  "trainer.gradient_accumulation_steps=$GA" "trainer.gradient_checkpointing=$GRADIENT_CHECKPOINTING" "trainer.max_train_steps=$MAX_STEPS"
  "trainer.num_warmup_steps=$WARMUP_STEPS" "trainer.save_interval=$SAVE_EVERY"
  "trainer.eval_interval=$EVAL_EVERY" "trainer.logging_frequency=$LOG_EVERY"
  "trainer.learning_rate.action_model=$LR" "trainer.learning_rate.qwen_vl_interface=$VLM_LR"
  "trainer.learning_rate.project_layers=$PROJECT_LR" "trainer.learning_rate.base=$PROJECT_LR"
  "trainer.checkpoint_steps=$CHECKPOINT_STEPS" "trainer.save_total_limit=$CHECKPOINT_COUNT" trainer.keep_step=-1 framework.vlm.lora.enabled=false 'trainer.freeze_modules=""')
if [[ -n "$ACTION_CHUNK" ]]; then
  CMD+=("framework.action_model.action_horizon=$ACTION_CHUNK")
fi
summary() {
  printf '运行名称：%s\nGPU：%s\n每卡 batch：%s；GA：%s；DP：%s；有效全局 batch：%s\n' "$RUN_NAME" "$GPUS" "$BATCH_SIZE" "$GA" "$DP" "$EFFECTIVE_BATCH"
  printf '动作 lr：%s；VLM lr：%s；更新数：%s；warmup：%s\n' "$LR" "$VLM_LR" "$MAX_STEPS" "$WARMUP_STEPS"
  printf '动作 chunk（连续帧数）：%s\n' "${ACTION_CHUNK:-按模型配置}"
  printf '整轮保存节点：%s（共%s份）；评估/日志间隔：%s/%s；workers/卡：%s；seed：%s\n' "$CHECKPOINT_STEPS" "$CHECKPOINT_COUNT" "$EVAL_EVERY" "$LOG_EVERY" "$NUM_WORKERS" "$SEED"
  printf '投影lr：%s；ZeRO-2/BF16；整轮生成总数：%s（best/final只引用已有节点）；best指标：val/active_normalized_mae，越低越好。\n' "$PROJECT_LR" "$CHECKPOINT_COUNT"
  printf 'VLM 梯度检查点：%s；NCCL协议：%s（auto在worker中清除NCCL_PROTO）\n' "$GRADIENT_CHECKPOINTING" "$NCCL_PROTOCOL"
  printf 'DeepSpeed配置：%s\n' "${DEEPSPEED_CONFIG:-原生默认}"
  printf 'CUDA分配器：%s\n' "$CUDA_ALLOCATOR"
  if [[ -n "$DEEPSPEED_CONFIG" ]]; then
    printf 'worker配置：export ACCELERATE_DEEPSPEED_CONFIG_FILE=%q\n' "$DEEPSPEED_CONFIG"
  fi
  printf 'worker协议设置：source %q; assembly_set_nccl_proto %q\n' "$ROOT/scripts/assembly/nccl_protocol.sh" "$NCCL_PROTOCOL"
  printf '输出目录：%s\nW&B：online，%s/%s\n' "$RUN_DIR" "$WANDB_ENTITY" "$WANDB_PROJECT"
  printf 'W&B 专用代理：%s；远端确认/补传状态：%s/wandb_health.json\n' "$WANDB_PROXY" "$RUN_DIR"
  printf '训练命令：'; printf '%q ' "${CMD[@]}"; printf '\n'
  printf '查询：\ntmux ls\ntmux attach -t %q\n' "=$RUN_NAME"
  printf "tmux list-panes -t %q -F 'pid=#{pane_pid} exited=#{pane_dead} exit_code=#{pane_dead_status}'\n" "$RUN_NAME:0"
  printf 'tmux capture-pane -p -t %q -S -100\ntail -n 100 -f %q\n' "$RUN_NAME:0.0" "$RUN_DIR/console.log"
  printf 'Ctrl+b 后按 d 脱离 tmux，训练继续。退出码记录：%s/exit_code\n' "$RUN_DIR"
}
summary
((DRY_RUN)) && exit 0
[[ -f "$CONFIG" && -f "$ROOT/scripts/assembly/train.py" ]] || fail '配置或训练入口不存在'
[[ -d "$DATA_ROOT" && -d "$MODEL_PATH" ]] || fail '数据或模型目录不存在'
[[ -s "$KEY_FILE" && -r "$KEY_FILE" ]] || fail 'W&B 凭据文件缺失或不可读'
[[ -f "$ROOT/scripts/assembly/wandb_guard.py" ]] || fail '缺少 W&B guard'
command -v tmux >/dev/null || fail '缺少 tmux'
command -v nvidia-smi >/dev/null || fail '缺少 nvidia-smi'
[[ ! -e "$RUN_DIR" ]] || fail "输出目录已存在：$RUN_DIR"
if tmux has-session -t "=$RUN_NAME" 2>/dev/null; then fail "tmux 会话已存在：$RUN_NAME"; fi
"$PYTHON" "$ROOT/scripts/assembly/wandb_guard.py" preflight --proxy "$WANDB_PROXY" --key-file "$KEY_FILE" || fail 'W&B 代理认证未通过'
"$PYTHON" - "$GPUS" <<'PY' || fail 'GPU 准入失败；不会抢占已有任务'
import subprocess,sys
for gpu in sys.argv[1].split(','):
    text=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()
    assert int(text) < 1024, f'GPU {gpu} 已使用 {text} MiB'
    apps=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    assert not apps, f'GPU {gpu} 存在计算进程'
PY
mkdir -p -- "$RUN_ROOT"
mkdir -- "$RUN_DIR"
summary > "$RUN_DIR/launch.txt"
WORKER="$RUN_DIR/worker.sh"
{
  printf '#!/usr/bin/env bash\nset -euo pipefail\n'
  printf 'cd -- %q\n' "$ROOT"
  printf 'export PATH=%q:"$PATH"\n' "$(dirname "$PYTHON")"
  printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$ROOT"
  # 本次 worker 明确使用已准入的代理，不继承 tmux 的旧代理或失效 ALL_PROXY。
  for proxy_key in HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy WANDB_HTTP_PROXY WANDB_HTTPS_PROXY; do
    printf 'export %s=%q\n' "$proxy_key" "$WANDB_PROXY"
  done
  printf 'export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1\n'
  printf 'export WANDB_BASE_URL=https://api.wandb.ai\n'
  printf 'export CUDA_VISIBLE_DEVICES=%q WANDB_MODE=online WANDB_NAME=%q\n' "$GPUS" "$RUN_NAME"
  printf 'export WANDB_PROJECT=%q WANDB_ENTITY=%q\n' "$WANDB_PROJECT" "$WANDB_ENTITY"
  printf 'export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=%q\n' "$GA"
  if [[ "$CUDA_ALLOCATOR" == default ]]; then
    printf 'unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF\n'
  fi
  if [[ -n "$DEEPSPEED_CONFIG" ]]; then
    printf 'export ACCELERATE_DEEPSPEED_CONFIG_FILE=%q\n' "$DEEPSPEED_CONFIG"
  else
    printf 'unset ACCELERATE_DEEPSPEED_CONFIG_FILE\n'
  fi
  printf 'export STARVLA_DISABLE_DEEPSPEED=0 ACCELERATE_USE_DEEPSPEED=true ACCELERATE_MIXED_PRECISION=bf16 ACCELERATE_DEEPSPEED_ZERO_STAGE=2 ACCELERATE_GRADIENT_CLIPPING=1.0 CUDA_DEVICE_ORDER=PCI_BUS_ID\n'
  printf 'source %q\nassembly_set_nccl_proto %q\n' "$ROOT/scripts/assembly/nccl_protocol.sh" "$NCCL_PROTOCOL"
  printf 'export CUDA_HOME=%q\n' "$(dirname "$(dirname "$PYTHON")")"
  printf 'export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1 OMP_NUM_THREADS=2\n'
  printf 'export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=/tmp/assembly_mpl\n'
  printf 'export WANDB_DIR=%q\n' "$RUN_DIR"
  printf 'export WANDB_API_KEY="$(tr -d '\''\\r\\n'\'' < %q)"\n' "$KEY_FILE"
  printf 'trap '\''rc=$?; printf "%%s\\n" "$rc" > %q'\'' EXIT\n' "$RUN_DIR/exit_code"
  printf 'cat -- %q | tee %q\n' "$RUN_DIR/launch.txt" "$RUN_DIR/console.log"
  # guard 与 torchrun 分离，训练结束后仍可完成补传；锁防止同一 run 双重补传。
  printf 'nohup %q %q watch --run-dir %q --proxy %q --key-file %q >> %q 2>&1 < /dev/null &\n' \
    "$PYTHON" "$ROOT/scripts/assembly/wandb_guard.py" "$RUN_DIR" "$WANDB_PROXY" "$KEY_FILE" "$RUN_DIR/wandb_guard.log"
  printf 'printf "%%s\\n" "$!" > %q\n' "$RUN_DIR/wandb_guard.pid"
  printf 'set +e\n'
  printf '%q ' "${CMD[@]}"; printf '2>&1 | tee -a %q\n' "$RUN_DIR/console.log"
  printf 'codes=("${PIPESTATUS[@]}")\nrc=${codes[0]}\nif ((rc == 0 && codes[1] != 0)); then rc=${codes[1]}; fi\nexit "$rc"\n'
} > "$WORKER"
chmod 700 "$WORKER"
printf -v SHELL_CMD 'exec bash %q' "$WORKER"
tmux new-session -d -s "$RUN_NAME" "$SHELL_CMD"
printf '已提交 tmux 会话：%s。请用日志中的 optimizer step 和 W&B 链接确认训练进展。\n' "$RUN_NAME"
