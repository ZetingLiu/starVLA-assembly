#!/usr/bin/env bash
# 一张 6000D，从 27k 继承策略，随后全参更新。每次使用独立输出目录。
set -euo pipefail
cd "$(dirname "$0")/../.."
py=/home/hello/miniforge3/envs/starVLA/bin/python
root=/data/zetingliu_6000d/checkpoints/starvla_assembly
base="$root/assembly-qwenpi-v3-4gpu-bs16-ga1-lr1e-4-20261125-r3"
export CUDA_VISIBLE_DEVICES=1 STARVLA_DISABLE_DEEPSPEED=1 PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
micro=1
used=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits)
if (( used > 1024 )); then echo "GPU 1 目前占用 ${used} MiB，请在空闲时启动。" >&2; exit 1; fi
export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=$((8 / micro))
kind=full27k
init=(--full-from-adapter "$base/checkpoints/steps_27000_vlm_lora_adapter")
keep=100
steps=300
warmup=15
eval_interval=100
if [[ ${1:-train} == fresh ]]; then
    kind=fullbase
    steps=6000
    warmup=300
    eval_interval=500
    init=(--full-from-base)
    keep=-1  # 新训练只保留最优和最终权重。
fi
id="$kind-gpu1-mb$micro-$(date +%Y%m%d-%H%M%S)-$$"
opts=()
case "${1:-train}" in
  bench) export WANDB_MODE=disabled; root="$PWD/benchmarks/full27k"; opts=(--benchmark --warmup_updates 1 --measure_updates 4);;
  train|fresh) export WANDB_MODE=online
    export HTTPS_PROXY="${ASSEMBLY_WANDB_PROXY:-http://127.0.0.1:7898}" HTTP_PROXY="${ASSEMBLY_WANDB_PROXY:-http://127.0.0.1:7898}"
    export https_proxy="$HTTPS_PROXY" http_proxy="$HTTP_PROXY" NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
    WANDB_API_KEY="$(cat /data/zetingliu_6000d/.wandb_api_key)"; export WANDB_API_KEY
    "$py" scripts/assembly/wandb_guard.py preflight;;
  *) exit 2;;
esac
echo "Output: $root/$id"
exec "$py" scripts/assembly/train.py --config "$base/config.full.yaml" "${init[@]}" "${opts[@]}" "run_id=$id" "run_root_dir=$root" framework.vlm.lora.enabled=false 'trainer.freeze_modules=""' "datasets.vla_data.per_device_batch_size=$micro" "trainer.gradient_accumulation_steps=$ACCELERATE_GRADIENT_ACCUMULATION_STEPS" "trainer.max_train_steps=$steps" "trainer.num_warmup_steps=$warmup" "trainer.keep_step=$keep" trainer.learning_rate.qwen_vl_interface=2e-6 trainer.learning_rate.action_model=1e-4 trainer.learning_rate.project_layers=1e-5 "trainer.eval_interval=$eval_interval" trainer.save_interval=1000000
