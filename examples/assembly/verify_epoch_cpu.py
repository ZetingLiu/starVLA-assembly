"""真实 Accelerate + 两个 CPU worker 验证跨轮抽样不重复。"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['NO_ALBUMENTATIONS_UPDATE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils

ROOT=Path('/data/zetingliu_6000d/starVLA-assembly')
OUT=Path('/data/zetingliu_6000d/analysis/assembly_20261124_descriptive/quality/epoch_cpu_validation.json')
# 直接执行生产入口中的独立 helper，避免入口解析参数或加载模型。
tree=ast.parse((ROOT/'scripts/assembly/train.py').read_text())
helper=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='reset_dataloader_for_epoch')
ns={}
exec(compile(ast.Module(body=[helper],type_ignores=[]),'<production_reset_helper>','exec'),ns)
reset=ns['reset_dataloader_for_epoch']

class MiniMixture(LeRobotMixtureDataset):
    def __init__(self):
        self.mode='train';self.epoch=0;self.seed=42
        self.datasets=[SimpleNamespace(trajectory_ids=np.array([0,7,15]),trajectory_lengths=np.array([2200,2210,2190]))]
        self._dataset_sampling_weights=np.array([1.])
        self._trajectory_sampling_weights=[np.array([1/3]*3)]
        self.drop_incomplete_action_chunks=True
        self._valid_step_bounds=[(0,15)]
    def __len__(self):return 24
    def __getitem__(self,index):
        _,episode,frame=self.sample_step(index)
        return np.array([self.epoch,episode,frame],dtype=np.int64)

def identity_collate(batch):return batch

def run_case(accelerator,persistent,reset_fn):
    dataset=MiniMixture()
    loader=accelerator.prepare_data_loader(DataLoader(dataset,batch_size=4,num_workers=2,persistent_workers=persistent,collate_fn=identity_collate))
    iterator=iter(loader);counter=0;records=[]
    for epoch in range(3):
        arr=np.concatenate([np.asarray(batch) for batch in iterator])
        records.append({'requested_epoch':epoch,'worker_epochs':np.unique(arr[:,0]).tolist(),
                        'sample_sha256':hashlib.sha256(arr[:,1:].tobytes()).hexdigest(),
                        'head_episode_frame':arr[:4,1:].tolist(),'main_dataset_epoch':dataset.epoch})
        if epoch<2:iterator,counter=reset_fn(loader,counter)
    # 测试进程结束前主动关闭本测试持久worker。
    it=getattr(loader.base_dataloader,'_iterator',None)
    if it is not None:it._shutdown_workers()
    return records

if __name__=='__main__':
    accelerator=Accelerator(cpu=True)
    old=run_case(accelerator,True,TrainerUtils._reset_dataloader)
    new=run_case(accelerator,False,reset)
    assert all(x['worker_epochs']==[0] for x in old)
    assert len({x['sample_sha256'] for x in old})==1
    assert [x['worker_epochs'] for x in new]==[[0],[1],[2]]
    assert len({x['sample_sha256'] for x in new})==3
    assert old[0]['sample_sha256']==new[0]['sample_sha256']
    result={'test_type':'real Accelerate DataLoaderShard + native mixture.sample_step + 2 CPU workers','old_persistent_workers_true':old,'new_persistent_workers_false_explicit_reset':new,'first_epoch_identical':True,'cross_epoch_refresh_verified':True}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
