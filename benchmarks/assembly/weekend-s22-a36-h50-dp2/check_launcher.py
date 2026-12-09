"""只执行help/dry-run/非法参数；不创建tmux、模型或W&B。"""
import json,subprocess,shlex,sys
from pathlib import Path
from omegaconf import OmegaConf
r=Path(__file__).resolve().parent;repo=r.parents[2];launch=repo/'scripts/train_weekend_s22_a36_2gpu_bs8_lr1e-4.sh'
def run(*args):
 p=subprocess.run(['bash',str(launch),*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);return p.returncode,p.stdout
rc,help=run('--help');assert rc==0
name='weekend-s22-a36-launcher-cpu-check';root=r/'dry-run-must-not-exist';assert not root.exists()
rc,text=run('--dry-run','--run_name',name,'--run_root',str(root));assert rc==0 and not root.exists()
line=next(x for x in text.splitlines() if x.startswith('训练命令：'));cmd=shlex.split(line.removeprefix('训练命令：'))
cfg=OmegaConf.merge(OmegaConf.load(cmd[cmd.index('--config')+1]),OmegaConf.from_dotlist([s for s in cmd if '=' in s and not s.startswith('--')]))
assert (cfg.framework.action_model.state_dim,cfg.framework.action_model.action_dim,cfg.framework.action_model.action_horizon)==(22,36,50)
assert cfg.trainer.max_train_steps==36725 and cfg.trainer.gradient_accumulation_steps==2 and cfg.datasets.vla_data.per_device_batch_size==8
assert list(cfg.trainer.checkpoint_steps)==[9182,18363,27544,36725]
errors={}
for args in [('--gpus','1,1'),('--batch_size','0'),('--lr','nan'),('--unknown','1'),('--gpus',),('--deepspeed_config','/tmp/not-a-real-config')]:
 rc,_=run(*args);assert rc!=0;errors[str(args)]=rc
rc,custom=run('--dry-run','--gpus','1,2','--batch_size','4','--gradient_accumulation_steps','4','--max_steps','1000','--warmup_steps','10','--deepspeed_config',str(repo/'examples/assembly/train_files/zero2_bucket50m.json'))
assert rc==0 and '[250,500,750,1000]' in custom and 'ACCELERATE_DEEPSPEED_CONFIG_FILE=' in custom
result=dict(status='passed',no_run_dir_created=not root.exists(),batch=8,ga=2,dp=2,gbs=32,max_steps=36725,checkpoint_steps=list(cfg.trainer.checkpoint_steps),invalid_args=errors,override_and_deepspeed_file=True)
(r/'launcher-cpu.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(result)
