"""本轮新授权的30 GPU-min控制器，所有初始化/失败/重复都记账。"""
import fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
repo=root.parents[3]
py='/home/hello/miniforge3/envs/starVLA/bin/python'
ledger=root/'ledger.json'
lock=(root/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
runs=json.loads(ledger.read_text()) if ledger.exists() else []
mb=int(sys.argv[1]);assert mb in (2,4,8)
assert len(set([r['mb'] for r in runs]+[mb]))<=3
used=sum(r['seconds'] for r in runs)
remaining=445-math.ceil(used)
assert remaining>=70, f'剩余{remaining}秒，不启动无法完成的窗口'
mem=subprocess.check_output(['nvidia-smi','--id=4,5,6,7','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
assert all(int(x)<1024 for x in mem.splitlines()),mem
label=f'mb{mb}-r{1+sum(r["mb"]==mb for r in runs)}'
env=os.environ.copy();env.update(ASSEMBLY_REPO=str(repo),PYTHONPATH=str(repo),CUDA_VISIBLE_DEVICES='4,5,6,7',CUDA_DEVICE_ORDER='PCI_BUS_ID',
 PATH=str(Path(py).parent)+':'+env['PATH'],CUDA_HOME=str(Path(py).parent.parent),NCCL_PROTO='LL',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
 WANDB_MODE='disabled',HF_HUB_OFFLINE='1',NO_ALBUMENTATIONS_UPDATE='1',TOKENIZERS_PARALLELISM='false',STARVLA_DISABLE_DEEPSPEED='0',
 ACCELERATE_USE_DEEPSPEED='true',ACCELERATE_MIXED_PRECISION='bf16',ACCELERATE_DEEPSPEED_ZERO_STAGE='2',ACCELERATE_GRADIENT_CLIPPING='1.0',ACCELERATE_GRADIENT_ACCUMULATION_STEPS=str(8//mb))
cmd=[py,'-u','-m','torch.distributed.run','--standalone','--nproc-per-node=4',str(root/'probe.py'),'--config',str(root.parent/'recipe-bs2.yaml'),
 '--full-from-base','--benchmark','--warmup_updates','1','--measure_updates','3',f'run_id={label}',f'run_root_dir={root}',
 f'trainer.gradient_accumulation_steps={8//mb}',f'datasets.vla_data.per_device_batch_size={mb}']
row=dict(run=label,mb=mb,ga=8//mb,status='running',start=time.time(),seconds=remaining,command=cmd);runs.append(row)
ledger.write_text(json.dumps(runs,indent=2)+'\n')
print('START',label,'remaining seconds',remaining,flush=True)
with (root/f'{label}.log').open('w') as log:
 result=subprocess.run(['timeout','-k','3',str(remaining),*cmd],env=env,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
row.update(seconds=math.ceil(time.time()-row['start']),rc=result.returncode,status='completed' if result.returncode==0 else 'failed')
ledger.write_text(json.dumps(runs,indent=2)+'\n');print(json.dumps(row),flush=True)
sys.exit(result.returncode)
