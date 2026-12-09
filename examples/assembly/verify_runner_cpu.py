"""不加载模型、不连接 W&B 的生产入口 API 检查。"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['STARVLA_DISABLE_DEEPSPEED']='1'
os.environ['WANDB_MODE']='disabled'
os.environ['NO_ALBUMENTATIONS_UPDATE']='1'
from pathlib import Path
import sys, runpy, tempfile, json, ast
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from omegaconf import OmegaConf
from starVLA.training import train_starvla as native
from starVLA.training.trainer_utils.config_tracker import wrap_config

ROOT=Path('/data/zetingliu_6000d/starVLA-assembly')
OUT=Path('/data/zetingliu_6000d/analysis/assembly_20261124_descriptive/quality/runner_cpu_validation')
OUT.mkdir(exist_ok=True)
base=native.VLATrainer
seen={}
def main_stub(cfg):
    seen['seed']=int(cfg.seed)
    seen['random']=torch.rand(4)

sys.argv=[str(ROOT/'scripts/assembly/train.py'),'--config',str(ROOT/'examples/assembly/train_files/qwenpi_v3_assembly_lora.yaml'),'seed=123']
source_path=ROOT/'scripts/assembly/train.py'
source_tree=ast.parse(source_path.read_text())
entry=next(node for node in source_tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
mod={'__file__':str(source_path),'__name__':'runner_cpu_test'}
with patch.object(native,'main',main_stub):
    # 将实际 main 函数体放在测试命名空间，保留内部类供 CPU API 检验。
    exec(compile(ast.Module(body=entry.body,type_ignores=[]),str(source_path),'exec'),mod)
Trainer=mod['AssemblyTrainer']
assert seen['seed']==123
assert torch.equal(seen['random'],torch.rand(4,generator=torch.Generator().manual_seed(123)))
config=mod['cfg'];config.output_dir=str(OUT)
t=Trainer.__new__(Trainer);t.config=wrap_config(config);t.output_path=OUT;t.val_examples=[]
t.accelerator=SimpleNamespace(is_main_process=True,device=torch.device('cpu'))
assert OmegaConf.to_container(t.config.datasets.vla_data.unwrap())['data_mix']=='assembly_train'
t._prepare_validation()
assert len(t.val_examples)==80 and t.active_mask.sum()==16
assert all(x['action'].shape==(16,27) and x['state'].shape==(1,27) and len(x['image'])==5 for x in t.val_examples)
manifest=json.loads((OUT/'validation_samples.json').read_text())
assert len({x['episode'] for x in manifest})==10
assert len({(x['episode'],x['frame']) for x in manifest})==80
# 次 rank 必须构造原生数据集以参与其内部同步，但不解码验证图像。
import starVLA.dataloader.lerobot_datasets as ld
calls=[]
t.accelerator.is_main_process=False
with patch.object(ld,'get_vla_dataset',side_effect=lambda *a,**k:(calls.append(1) or SimpleNamespace(datasets=[object()]))):
    t._prepare_validation()
assert calls==[1]
t.accelerator.is_main_process=True
# W&B 模拟门禁：在线通过，离线、未启用、配置上传失败均拒绝。
import wandb
results={}
for case,enabled,offline,update_error in [('online',True,False,False),('offline',True,True,False),('disabled',False,False,False),('update_error',True,False,True)]:
    fake_run=SimpleNamespace(settings=SimpleNamespace(_offline=offline),id='mock',url='mock://not-a-real-run',name='mock')
    def fake_native(self):self._wandb_enabled=enabled
    def fake_update(*a,**kw):
        if update_error:raise RuntimeError('模拟配置上传失败')
    with patch.object(base,'_init_wandb',fake_native),patch.object(wandb,'run',fake_run),patch.object(wandb,'config',SimpleNamespace(update=fake_update)):
        try:t._init_wandb();accepted=True
        except RuntimeError:accepted=False
    assert accepted==(case=='online'),case
    results[case]={'accepted':accepted}
# 删除模拟运行链接，避免与正式 online 证据混淆。
(OUT/'wandb_run.json').unlink(missing_ok=True)
result={'test_type':'CPU real loader + mocked W&B; no model/GPU/W&B run','seed_override':123,'seed_before_main_verified':True,'nested_unwrap':True,'validation_samples':80,'active_dimensions':int(t.active_mask.sum()),'nonmain_constructs_dataset':True,'wandb_gate':results}
(OUT/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False,indent=2))
