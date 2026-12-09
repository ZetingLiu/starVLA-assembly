"""Small eight-GPU NCCL collective check, with no model or optimizer."""

from datetime import timedelta
import json
import os

import torch
import torch.distributed as dist


local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl", timeout=timedelta(seconds=45))
rank = dist.get_rank()
world = dist.get_world_size()
for dtype in (torch.float32, torch.bfloat16):
    value = torch.full((262144,), rank + 1, device="cuda", dtype=dtype)
    dist.all_reduce(value)
    assert bool((value == world * (world + 1) // 2).all())
    del value
torch.cuda.synchronize()
print(json.dumps({"rank": rank, "gpu": torch.cuda.get_device_name(local_rank),
                  "nccl": torch.cuda.nccl.version(), "world_size": world,
                  "result": "FP32_BF16_ALLREDUCE_OK"}), flush=True)
dist.barrier()
dist.destroy_process_group()
