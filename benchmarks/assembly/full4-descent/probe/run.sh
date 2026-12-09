#!/bin/bash
set -eu
cd /data/zetingliu_6000d/starVLA-assembly
py=/home/hello/miniforge3/envs/starVLA/bin/python
export ASSEMBLY_REPO="$PWD" PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=4,5,6,7 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATH="/home/hello/miniforge3/envs/starVLA/bin:$PATH" CUDA_HOME=/home/hello/miniforge3/envs/starVLA
export NCCL_PROTO=LL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 WANDB_MODE=disabled HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false
export STARVLA_DISABLE_DEEPSPEED=0 ACCELERATE_USE_DEEPSPEED=true ACCELERATE_MIXED_PRECISION=bf16 ACCELERATE_DEEPSPEED_ZERO_STAGE=2 ACCELERATE_GRADIENT_CLIPPING=1.0
d="$PWD/benchmarks/assembly/full4-descent"
root="$d/probe"
for mb in "${@}"; do
  if nvidia-smi --id=4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1024 {bad=1} END{exit !bad}'; then echo 'device busy'; exit 1; fi
  ga=$((8/mb)); export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=$ga
  id="mb$mb-$(date +%H%M%S)"
  elapsed=$(awk '{s+=$3}END{print int(s+0.999)}' "$root/cost.tsv")
  remaining=$((445-elapsed)); ((remaining>=50)) || exit 2
  start=$(date +%s)
  echo "start $id ga=$ga budget=$remaining"
  rc=0
  timeout -k 3 "$remaining" "$py" -m torch.distributed.run --standalone --nproc-per-node=4 "$root/train_probe.py" --config "$d/recipe.yaml" --full-from-base --benchmark --warmup_updates 4 --measure_updates 8 "run_id=$id" "run_root_dir=$root" "trainer.gradient_accumulation_steps=$ga" "datasets.vla_data.per_device_batch_size=$mb" >"$root/$id.log" 2>&1 || rc=$?
  echo "$id $rc $(($(date +%s)-start))" >>"$root/cost.tsv"
  ((rc==0)) || exit "$rc"
done
