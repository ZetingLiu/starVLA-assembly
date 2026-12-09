#!/usr/bin/env bash
# 独立配方；所有通用参数仍由既有启动器解析、检查并传给实际训练入口。
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  cat <<'HELP'
周末 S22/A36/H50：去掉状态TCP、夹爪、腰部；动作去掉夹爪与腰部。
默认GPU 1,2，BS8/GA2，有效batch32，36725次更新≈4个等效epoch。
整轮保存9182/18363/27544/36725四份；W&B online + tmux。
更改有效batch后，需重新计算max_steps≈4×293794/有效batch。
--dry-run仅打印命令；其余参数见下面的通用入口说明。
HELP
  exec bash "$repo/scripts/train_assembly_fullbase_4gpu_bs8_lr1e-4.sh" --help
fi
exec bash "$repo/scripts/train_assembly_fullbase_4gpu_bs8_lr1e-4.sh" \
  --config "$repo/examples/assembly/train_files/weekend_s22_a36_h50.yaml" \
  --data_root '/data/zetingliu_6000d/demo/FunSim_周末数采_20261204/dataset' \
  --gpus 1,2 --batch_size 8 --gradient_accumulation_steps 2 \
  --nccl_proto auto --cuda_allocator default --max_steps 36725 --checkpoint_count 4 "$@"
