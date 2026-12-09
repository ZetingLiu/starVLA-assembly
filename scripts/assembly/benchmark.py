"""有总预算上限的本地 ATTUNE 实验记录器；每次仅运行一个原生训练候选。"""
import argparse,fcntl,hashlib,json,os,signal,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parents[2]
O=P/'benchmarks/assembly';O.mkdir(parents=True,exist_ok=True)
a=argparse.ArgumentParser();a.add_argument('--workers',type=int,required=True);a.add_argument('--repeat',type=int,required=True);a.add_argument('--batch',type=int,default=16);a.add_argument('--timeout',type=int,default=300);a.add_argument('--no-checkpointing',action='store_true');a.add_argument('--deterministic',action='store_true');x=a.parse_args()
lock=(O/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
lp=O/'ledger.json';ledger=json.loads(lp.read_text()) if lp.exists() else {'budget_gpu_seconds':1800,'max_candidates':3,'runs':[],'protocol':{'warmup':4,'measure':8,'seed':42,'schedule_steps':30000,'warmup_schedule':1000,'search':'有限单因素搜索 num_workers；batch和GA固定','repeats':2,'relative_noise_threshold':0.03,'loss_tolerance':{'rtol':1e-4,'atol':1e-5},'grad_tolerance':{'rtol':1e-3,'atol':1e-4}}}
assert all(r['status']!='running' for r in ledger['runs']), '存在未结算的实验，先检查进程'
candidate=f'mb{x.batch}-workers{x.workers}' + ('-nogc' if x.no_checkpointing else '') + ('-deterministic' if x.deterministic else '')
assert len({r['candidate'] for r in ledger['runs']}|{candidate})<=ledger['max_candidates']
used=sum(r['gpu_seconds'] for r in ledger['runs']);remaining=ledger['budget_gpu_seconds']-used
assert remaining>60, '剩余预算不足'
name=f'{candidate}-r{x.repeat}';out=O/name;assert not out.exists(), '不得覆盖已有实验'
# 启动前确认GPU 1无人占用；仅使用本任务设备，不终止任何外部进程。
query=subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
assert int(query.strip())<1024, query
out.mkdir()
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',STARVLA_DISABLE_DEEPSPEED='1',STARVLA_DDP_FIND_UNUSED_PARAMETERS='1',WANDB_MODE='disabled',ACCELERATE_GRADIENT_ACCUMULATION_STEPS='1',TOKENIZERS_PARALLELISM='false',NO_ALBUMENTATIONS_UPDATE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(P),MPLCONFIGDIR='/tmp/assembly_mpl')
cmd=['/home/hello/miniforge3/envs/starVLA/bin/python','scripts/assembly/train.py','--config','examples/assembly/train_files/qwenpi_v3_assembly_lora.yaml','--benchmark',f'run_id={name}',f'run_root_dir={O}',f'datasets.vla_data.num_workers={x.workers}',f'datasets.vla_data.per_device_batch_size={x.batch}','trainer.max_train_steps=30000','trainer.num_warmup_steps=1000','trainer.logging_frequency=1']
if x.no_checkpointing:cmd.append('trainer.gradient_checkpointing=false')
if x.deterministic:env.update(ASSEMBLY_DETERMINISTIC='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
record={'name':name,'candidate':candidate,'status':'running','started':time.time(),'command':cmd,'gpu_seconds':0,'timeout':min(x.timeout,int(remaining)),'pid':None,'environment':{k:env.get(k) for k in ['ASSEMBLY_DETERMINISTIC','CUBLAS_WORKSPACE_CONFIG','CUDA_VISIBLE_DEVICES']}}
ledger['runs'].append(record)
def save():
 tmp=lp.with_suffix('.tmp');tmp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2));tmp.replace(lp)
save()
identity={'source_sha256':{str(p.relative_to(P)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['starVLA','scripts/assembly','examples/assembly'] for p in (P/folder).rglob('*') if p.suffix in ['.py','.yaml']},'model_identity_kind':'stat清单，非内容hash','model_files':{p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in Path('/data/vla/starVLA/base_model/Qwen3-VL-4B-Instruct').glob('*') if p.is_file()},'data_split':json.loads(Path('/data/zetingliu_6000d/analysis/assembly_20261124_descriptive/quality/split.json').read_text()),'gpu':subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True)}
(out/'identity.json').write_text(json.dumps(identity,ensure_ascii=False,indent=2))
try:
 with (out/'console.log').open('w') as log:
  child=subprocess.Popen(cmd,env=env,cwd=P,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);record['pid']=child.pid;save()
  try:code=child.wait(timeout=record['timeout'])
  except subprocess.TimeoutExpired:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   code=124
 record['exit_code']=code
 record['status']='passed' if code==0 and (out/'benchmark.json').exists() else 'failed'
finally:
 record['gpu_seconds']=time.time()-record['started'];record['ended']=time.time();save()
print(json.dumps(record,ensure_ascii=False),flush=True)
raise SystemExit(0 if record['status']=='passed' else 1)
