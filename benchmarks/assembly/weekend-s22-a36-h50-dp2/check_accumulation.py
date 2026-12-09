"""真实CPU Accelerate DataLoader跨轮边界；与固定GA引擎边界对齐。"""
import json,os
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',STARVLA_DISABLE_DEEPSPEED='1')
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

def check(ga,sync_loader):
 a=Accelerator(cpu=True,gradient_accumulation_steps=ga)
 a.gradient_state.plugin_kwargs['sync_with_dataloader']=sync_loader
 a.step=0
 model=torch.nn.Linear(1,1)
 # 真实双卡一轮的micro数量为18363（BS8）或36725（BS4），均有余数。
 loader=a.prepare_data_loader(DataLoader(torch.arange(2*ga+1),batch_size=1))
 got=[];step=0
 for epoch in range(3):
  for batch in loader:
   step+=1
   with a.accumulate(model):
    if a.sync_gradients:got.append(step)
 return got,[i for i in range(1,step+1) if i%ga==0]
result={}
for ga in (2,4):
 old,engine=check(ga,True);new,engine=check(ga,False)
 assert old!=engine and new==engine
 result[str(ga)]=dict(old_accelerate_update_microsteps=old,fixed_engine_update_microsteps=engine,new_accelerate_update_microsteps=new)
p=Path(__file__).with_name('accumulation-cpu.json');p.write_text(json.dumps(dict(status='passed',layer='真实CPU Accelerate，DeepSpeed固定GA边界按其引擎公式比对；GPU长轮边界未跑',cases=result),ensure_ascii=False,indent=2)+'\n');print(result)
