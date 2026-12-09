"""补全 ATTUNE 实验身份；只读数据和 CPU 环境，不启动训练或初始化 CUDA。"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
QUALITY=Path('/data/zetingliu_6000d/analysis/assembly_20261124_descriptive/quality')
DATA=Path('/data/zetingliu_6000d/datasets/assembly_stream30_joints27')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'benchmarks/assembly')
    p.add_argument('--output',type=Path)
    p.add_argument('--extra-json',type=Path,help='附加主机CUDA/驱动/拓扑/协议证据JSON，保留独立来源')
    p.add_argument('--gpu-index',type=int,help='仅调用nvidia-smi只读查询，不初始化CUDA；可在宿主运行')
    a=p.parse_args();out=a.output or a.root/'identity_supplement.json'
    deps={}
    for package in ['torch','torchvision','transformers','accelerate','peft','diffusers','numpy','pandas','av','omegaconf','wandb','safetensors','pillow']:
        try:deps[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:deps[package]=None
    import torch
    cuda={'torch_cuda_build':torch.version.cuda,'torch_hip_build':torch.version.hip,'torch_git_version':torch.version.git_version,'cuda_initialized':torch.cuda.is_initialized()}
    assert not cuda['cuda_initialized'], '本工具不得初始化CUDA'
    envkeys=['CUDA_VISIBLE_DEVICES','STARVLA_DISABLE_DEEPSPEED','STARVLA_DDP_FIND_UNUSED_PARAMETERS','ACCELERATE_GRADIENT_ACCUMULATION_STEPS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NCCL_P2P_DISABLE','NCCL_IB_DISABLE','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE']
    files=[QUALITY/'source_numeric_manifest.csv',QUALITY/'split.json',QUALITY/'recomputed_train_stats.json']
    files += [DATA/s/'meta'/n for s in ['train','val'] for n in ['info.json','modality.json','stats.json','stats_gr00t.json']]
    source=json.loads((DATA/'train/meta/info.json').read_text())['source_dataset'];source=Path(source)
    videos=[{'path':str(p.relative_to(source)),'size_bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in sorted((source/'videos').rglob('*.mp4'))]
    import csv
    bad=[]
    with (QUALITY/'source_numeric_manifest.csv').open() as f:
        for row in csv.DictReader(f):
            path=source/row['path']
            if not path.exists() or sha(path)!=row['sha256']:bad.append(row['path'])
    result={'captured_at_unix':time.time(),'scope':'补充采集时状态；不是既往实验启动前快照；不可单独证明既往运行资产未变化','python':platform.python_version(),'platform':platform.platform(),'dependencies':deps,'cuda':cuda,'current_environment':{k:os.environ.get(k) for k in envkeys},'asset_sha256':{str(f):sha(f) if f.exists() else None for f in files},'source_numeric_manifest_current_mismatches':bad,'video_identity_kind':'stat清单，非逐字节内容hash','video_files':videos,'measurement_label':'加载+更新（含输入CPU哈希及CUDA同步，排除日志/进度条）；非完整wall吞吐'}
    if a.gpu_index is not None:
        cmd=['nvidia-smi',f'--id={a.gpu_index}','--query-gpu=name,uuid,driver_version,memory.total','--format=csv']
        result['gpu_query_command']=cmd
        try:result['gpu_query']=subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT)
        except (subprocess.CalledProcessError,FileNotFoundError) as exc:result['gpu_query_error']=str(exc)
        try:result['gpu_topology']=subprocess.check_output(['nvidia-smi','topo','-m'],text=True,stderr=subprocess.STDOUT)
        except (subprocess.CalledProcessError,FileNotFoundError) as exc:result['gpu_topology_error']=str(exc)
    if a.extra_json:result['external_evidence']={'source':str(a.extra_json),'sha256':sha(a.extra_json),'content':json.loads(a.extra_json.read_text())}
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2));tmp.replace(out)
    print(out)
    if bad:raise SystemExit('源数值文件与审计清单不一致，缓存不能复用')
if __name__=='__main__':main()
