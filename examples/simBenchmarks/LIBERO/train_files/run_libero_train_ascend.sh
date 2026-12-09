#!/usr/bin/env bash
# Ascend 910 NPU training launcher for LIBERO (adapted from run_libero_train.sh).
set -euo pipefail

# === Ascend / HCCL ===
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# === Please modify the following paths according to your environment ===
Framework_name=QwenGR00T
freeze_module_list='qwen_vl_interface'
base_vlm=playground/Pretrained_models/Qwen3-VL-4B-Instruct
config_yaml=./examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero_ascend.yaml
libero_data_root=playground/Datasets/LEROBOT_LIBERO_DATA
data_mix=libero_all
run_root_dir=./playground/Checkpoints
run_id=libero_ascend_qwen3gr00t
# === End of environment variable configuration ===

export WANDB_MODE="${WANDB_MODE:-disabled}"
export TOKENIZERS_PARALLELISM=false

output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

# Count NPUs (fallback to 1)
if command -v npu-smi &>/dev/null; then
  num_processes=${NUM_PROCESSES:-$(npu-smi info -l 2>/dev/null | grep -c "NPU ID" || echo 1)}
else
  num_processes=${NUM_PROCESSES:-1}
fi
echo "Using ${num_processes} NPU process(es)"

cd "$(dirname "$0")/../../../.."

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${num_processes}" \
  starVLA/training/train_starvla.py \
  --config_yaml "${config_yaml}" \
  --framework.name "${Framework_name}" \
  --framework.qwenvl.base_vlm "${base_vlm}" \
  --datasets.vla_data.data_root_dir "${libero_data_root}" \
  --datasets.vla_data.data_mix "${data_mix}" \
  --datasets.vla_data.per_device_batch_size 4 \
  --datasets.vlm_data.per_device_batch_size 2 \
  --trainer.vla_data.video_backend torchvision_av \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.max_train_steps 80000 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 100 \
  --trainer.eval_interval 100 \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}"
