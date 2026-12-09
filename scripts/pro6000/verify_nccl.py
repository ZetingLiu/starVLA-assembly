"""Run with torchrun on available GPUs to check NCCL initialization/reduction."""
import os
import ctypes
from datetime import timedelta
import torch
import torch.distributed as dist

rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl', timeout=timedelta(seconds=60))
world = dist.get_world_size()
nccl = ctypes.CDLL(os.path.join(os.environ['CONDA_PREFIX'], 'runtime/nccl/nvidia/nccl/lib/libnccl.so.2'))
nccl_version = ctypes.c_int()
assert nccl.ncclGetVersion(ctypes.byref(nccl_version)) == 0
for size in [1, 262144, 4194304]:
    x = torch.full((size,), rank + 1., device=f'cuda:{rank}')
    dist.all_reduce(x)
    assert torch.all(x == world * (world + 1) / 2), (rank, size)
    if rank == 0:
        print('NCCL_ALL_REDUCE_OK', world, size, nccl_version.value, flush=True)
dist.destroy_process_group()
