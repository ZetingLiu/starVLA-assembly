"""复用正式入口，仅替换短测结果收集；不启动验证或保存大权重。"""
import json,os,sys,time
from pathlib import Path
ROOT=Path(os.environ['ASSEMBLY_REPO']);sys.path.insert(0,str(ROOT))
if __name__=='__main__':
 import torch
 from starVLA.training import train_starvla as native
 from scripts.assembly import train
 original_main=native.main
 def wrapped_main(cfg):
  parent=native.VLATrainer
  class QuickTrainer(parent):
   def prepare_training(self):
    super().prepare_training()
    self.initial_updates=self.model.global_steps
    self.wall_start=time.perf_counter()
    self.sampled_master=[]
    for group in self.model.optimizer.single_partition_of_fp32_groups:
     count=min(4096,group.numel())
     ids=torch.arange(count,device=group.device,dtype=torch.long)*(group.numel()-1)//max(1,count-1)
     self.sampled_master.append((group,ids,group.detach()[ids].clone()))
   def _finalize_training(self):
    torch.cuda.synchronize()
    assert self.model.global_steps==self.completed_steps==4 and not self.model.skipped_steps
    deltas=[float((g.detach()[ids]-before).abs().max()) for g,ids,before in self.sampled_master]
    out=dict(rank=self.accelerator.process_index,records=self.records,updates=self.model.global_steps,
             skipped_steps=self.model.skipped_steps,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,master_sample_delta_max=deltas,
             elapsed_training_s=time.perf_counter()-self.wall_start)
    dest=self.output_path/f'rank-{self.accelerator.process_index}.json'
    dest.write_text(json.dumps(out,indent=2)+'\n')
    self.accelerator.wait_for_everyone()
  native.VLATrainer=QuickTrainer
  return original_main(cfg)
 native.main=wrapped_main
 train.main()
