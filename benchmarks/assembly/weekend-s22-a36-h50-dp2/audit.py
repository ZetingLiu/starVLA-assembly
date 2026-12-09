"""只读审计；源码与元数据逐字节hash，权重和大媒体用stat清单。"""
import hashlib,importlib.metadata as md,json,subprocess,datetime
from pathlib import Path
r=Path(__file__).resolve().parent;repo=r.parents[2]
data=Path('/data/zetingliu_6000d/demo/FunSim_周末数采_20261204/dataset');base=Path('/data/vla/starVLA/base_model/Qwen3-VL-4B-Instruct')
def stat_files(root):
 return {str(p.relative_to(root)):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in sorted(root.rglob('*')) if p.is_file()}
def read(cmd):
 p=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);return dict(rc=p.returncode,text=p.stdout)
sources=list((repo/'starVLA').rglob('*.py'))+list((repo/'examples/assembly').rglob('*.py'))+list((repo/'scripts/assembly').glob('*.py'))+list(r.glob('*.py'))+list((repo/'examples/assembly/train_files').glob('*.yaml'))+[repo.parent/'handoff/weekend41/server_s22_a36.py']
sources += list((repo.parent/'handoff/weekend41').glob('*s22*.sh')) + [repo/'scripts/train_assembly_fullbase_4gpu_bs8_lr1e-4.sh', repo/'scripts/train_weekend_s22_a36_2gpu_bs8_lr1e-4.sh', repo/'examples/assembly/train_files/zero2_bucket50m.json']
metadata=[p for p in data.rglob('*') if p.is_file() and ('meta' in p.parts or p.name=='seeds.json')]+[Path('/data/zetingliu_6000d/analysis/funsim-weekend-qc-20261207/首帧筛查.json')]
result=dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),git=read(['git','-C',str(repo),'rev-parse','HEAD']),versions={k:md.version(k) for k in ('torch','transformers','accelerate','deepspeed','numpy','torchvision','omegaconf','websockets')},gpu=read(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv']),topology=read(['nvidia-smi','topo','-m']),source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},metadata_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in metadata},data_stat=stat_files(data),base_stat=stat_files(base),asset_identity_note='源码/元数据逐字节SHA256；数据视频/Parquet与基础权重只做stat清单，不是强内容完整性证明。当前checkout无可访问git元数据，以源码hash标识。未调用上游ATTUNE CLI。')
(r/'identity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print('identity recorded',len(sources),'source files',len(metadata),'metadata files')
