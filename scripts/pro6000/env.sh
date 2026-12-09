#!/usr/bin/env bash
# Source this file before using the isolated Blackwell training environment.
_starvla_env="${STARVLA_ENV_PREFIX:-/data/miniconda3/envs/starvla-pro6000}"
if [[ ! -x "$_starvla_env/bin/python" ]]; then
  echo "Missing StarVLA environment: $_starvla_env" >&2
  return 1 2>/dev/null || exit 1
fi
export PATH="$_starvla_env/bin:$PATH"
export CONDA_PREFIX="$_starvla_env"
export CONDA_DEFAULT_ENV=starvla-pro6000
export PYTHONNOUSERSITE=1
# User-selected physical GPUs; visible CUDA devices are remapped to 0 and 1.
export CUDA_VISIBLE_DEVICES=6,7
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# This machine has a verified isolated NCCL 2.31.2 runtime. Torch 2.7.1's
# bundled NCCL 2.26.2 previously stalled in multi-GPU initialization here.
_starvla_nccl="$_starvla_env/runtime/nccl/nvidia/nccl/lib/libnccl.so.2"
if [[ ! -f "$_starvla_nccl" ]]; then
  echo "Missing isolated NCCL runtime: $_starvla_nccl" >&2
  return 1 2>/dev/null || exit 1
fi
case ":${LD_PRELOAD:-}:" in
  *":$_starvla_nccl:"*) ;;
  *) export LD_PRELOAD="$_starvla_nccl${LD_PRELOAD:+:$LD_PRELOAD}" ;;
esac
export STARVLA_DDP_FIND_UNUSED_PARAMETERS=1
export STARVLA_DISABLE_DEEPSPEED="${STARVLA_DISABLE_DEEPSPEED:-1}"
unset _starvla_env _starvla_nccl
