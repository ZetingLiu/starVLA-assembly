import os
os.environ.update(CUDA_VISIBLE_DEVICES='', STARVLA_DISABLE_DEEPSPEED='1', WANDB_MODE='disabled', NO_ALBUMENTATIONS_UPDATE='1', OPENBLAS_NUM_THREADS='1')
import ast,sys,json,tempfile,copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch,numpy as np,pyarrow.parquet as pq
from omegaconf import OmegaConf
repo=Path('/data/zetingliu_6000d/starVLA-assembly');sys.path[:0]=[str(repo),str(repo.parent/'handoff/weekend41')]
out=repo/'benchmarks/assembly/weekend-s22-a36-h50-dp2'
from starVLA.weekend_layout import *
from server_s22_a36 import Policy
from contract import TASK
from starVLA.dataloader.lerobot_datasets import get_vla_dataset
cfg=OmegaConf.load(repo/'examples/assembly/train_files/weekend_s22_a36_h50.yaml');validate_config(cfg)
oldcfg=OmegaConf.load(repo/'examples/assembly/train_files/weekend41_h50.yaml')
new=get_vla_dataset(cfg.datasets.vla_data,action_horizon=50);old=get_vla_dataset(oldcfg.datasets.vla_data,action_horizon=50)
assert len(new)==len(old)==293794
for a,b in zip(new._eligible_starts[0],old._eligible_starts[0]):np.testing.assert_array_equal(a,b)
for i in range(1000): assert new.sample_step(i)[1:]==old.sample_step(i)[1:]
assert np.allclose(new.trajectory_sampling_weights[0],np.ones(98)/98)
ds=new.datasets[0];seeds=json.loads((ds.dataset_path/'seeds.json').read_text());ep=seeds.index(54003)
raw=ds.get_step_data(ep,1);norm=ds.transforms(copy.deepcopy(raw));sample=ds._pack_sample(norm)
legacy=old.datasets[0]._pack_sample(old.datasets[0].transforms(copy.deepcopy(raw)))
np.testing.assert_array_equal(sample['state'],project_state(legacy['state']));np.testing.assert_array_equal(sample['action'],project_action(legacy['action']))
meta=ds.trajectory_ids_to_metadata[ep];f=ds.dataset_path/ds.data_path_pattern.format(chunk_index=meta['data/chunk_index'],file_index=meta['data/file_index'])
t=pq.read_table(f,columns=['frame_index','timestamp','action'],filters=[('episode_index','=',ep)]).slice(1,50)
np.testing.assert_array_equal(t['frame_index'].to_numpy(),np.arange(1,51));np.testing.assert_allclose(t['timestamp'].to_numpy(),np.arange(1,51)/30,atol=1e-6)
np.testing.assert_array_equal(raw['action.full41'],np.array(t['action'].to_pylist(),dtype=np.float32))
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)/'stats.json';new.save_dataset_statistics(p);stats=json.loads(p.read_text())['new_embodiment']
policy=Policy(None,stats);views=[np.asarray(im) for im in sample['image']]
prepared=policy.prepare(views,raw['state.full41'][0],TASK)
np.testing.assert_array_equal(prepared['state'],sample['state'])
np.testing.assert_allclose(policy.decode(sample['action']),raw['action.full41'],atol=5e-7)
poison=raw['state.full41'][0].copy();poison[list(range(14))+FIXED]+=1000
np.testing.assert_array_equal(policy.prepare(views,poison,TASK)['state'],sample['state'])
# 用实际LayerwiseFM头的小模型检查：原始标签中被排除的5维梯度严格为零；其余36维有梯度。
from starVLA.model.modules.action_model.LayerwiseFM_ActionHeader import LayerwiseFlowmatchingActionHead
small=copy.deepcopy(cfg);dc=small.framework.action_model.diffusion_model_cfg
for k,v in dict(action_dit_hidden_dim=32,input_embedding_dim=32,cross_attention_dim=32,attention_head_dim=8,num_attention_heads=4,num_layers=2,dropout=0.,final_dropout=False).items():dc[k]=v
small.framework.action_model.num_target_vision_tokens=2
torch.manual_seed(42);head=LayerwiseFlowmatchingActionHead(small)
labels=torch.randn(2,50,41,requires_grad=True);hidden=[torch.randn(2,5,32) for _ in range(2)]
torch.manual_seed(99);loss=head(hidden,project_action(labels));loss.backward()
assert torch.isfinite(loss) and torch.isfinite(labels.grad).all()
assert not labels.grad[...,FIXED].any() and labels.grad[...,ACTION_INDICES].abs().sum()>0
saved_grad={n:p.grad.clone() for n,p in head.named_parameters() if p.grad is not None}
changed=labels.detach().clone();changed[...,FIXED]+=1000
head.zero_grad();torch.manual_seed(99);other=head(hidden,project_action(changed));other.backward()
assert torch.equal(loss.detach(),other.detach())
for n,p in head.named_parameters():
 if n in saved_grad:assert torch.equal(saved_grad[n],p.grad),n
# 从实际训练入口取Trainer，构造80个真实验证样本并验证索引映射。
from starVLA.training import train_starvla as native
from starVLA.training.trainer_utils.config_tracker import wrap_config
from scripts.assembly import train
captured={}
def stub(c):captured.update(cfg=c,cls=native.VLATrainer)
argv=['train.py','--config',str(repo/'examples/assembly/train_files/weekend_s22_a36_h50.yaml'),'--full-from-base']
with patch.object(sys,'argv',argv),patch.object(native,'main',stub): train.main()
cls=captured['cls'];v=cls.__new__(cls);v.config=wrap_config(captured['cfg']);v.output_path=out;v.val_examples=[];v.accelerator=SimpleNamespace(is_main_process=True)
v._prepare_validation()
assert len(v.val_examples)==80 and all(x['action'].shape==(50,36) and x['state'].shape==(1,22) for x in v.val_examples)
assert v.active_mask.shape==(36,) and v.enabled_metric_columns==[26,28]
vc=copy.deepcopy(cfg.datasets.vla_data);vc.data_mix='assembly_weekend_validation'
val=get_vla_dataset(vc,mode='eval',action_horizon=50).datasets[0]
vr=val.get_step_data(0,0);vs=val._pack_sample(val.transforms(copy.deepcopy(vr)))
vp=policy.prepare([np.asarray(im) for im in vs['image']],vr['state.full41'][0],TASK)
np.testing.assert_array_equal(vp['state'],vs['state'])
np.testing.assert_allclose(policy.decode(vs['action']),vr['action.full41'],atol=5e-7)
np.testing.assert_array_equal(vs['state'],v.val_examples[0]['state'])
np.testing.assert_array_equal(vs['action'],v.val_examples[0]['action'])
# 保存hook独立测试见check_saving.py，支持新增等效epoch日志。
result=dict(status='passed',type='CPU真实数据和小型真实动作头；未加载完整模型',eligible_starts=293794,trajectories=98,same_start_sets=True,same_1000_draws=True,trajectory_sampling='uniform_98_then_uniform_start_with_replacement',train_sample_state=[1,22],train_sample_action=[50,36],raw_continuous_frames=[1,50],normalization_exact=True,validation_uses_training_stats=True,physical_roundtrip_atol=5e-7,fixed_label_gradients_zero=True,poison_fixed_labels_loss_and_parameter_gradients_identical=True,head_loss=float(loss),validation_samples=80,active_action_dimensions=int(v.active_mask.sum()),enabled_model_indices=v.enabled_metric_columns,checkpoint_steps=[9182,18363,27544,36725])
(out/'cpu-validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
