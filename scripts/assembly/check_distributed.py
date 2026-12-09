"""正式训练前验证同一GPU组合的NCCL通信，不加载模型。"""
import datetime,json,os,time
from pathlib import Path
import torch
import torch.distributed as dist
start=time.time()
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=40))
x=torch.ones(1024,device='cuda');dist.all_reduce(x);torch.cuda.synchronize()
assert bool(torch.all(x==dist.get_world_size()))
if dist.get_rank()==0:
 result={'status':'passed','world_size':dist.get_world_size(),'seconds':time.time()-start,'gpu_names':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],'NCCL_PROTO':os.environ.get('NCCL_PROTO')}
 Path('benchmarks/assembly/distributed_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
dist.destroy_process_group()
