"""双卡短测。将实际启动器 dry-run 的命令切换到固定窗口的训练探针。"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
BIN = Path('/home/hello/miniforge3/envs/starVLA/bin')
CONFIG = REPO/'examples/assembly/train_files/weekend_s22_a36_h50.yaml'
DATA = '/data/zetingliu_6000d/demo/FunSim_周末数采_20261204/dataset'
UUIDS = ['GPU-03bb39a4-1795-03e4-3d6a-886664c51ee5','GPU-99bb1585-da6b-0f83-f9e2-e7a93a993643']
LEDGER = ROOT/'ledger.json'


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def admission():
    out = []
    for index, uuid in enumerate(UUIDS, 1):
        smi = ['nvidia-smi','-i',str(index)]
        line = subprocess.check_output(smi+['--query-gpu=index,uuid,memory.used,utilization.gpu,memory.total','--format=csv,noheader,nounits'], text=True).strip()
        gpu, actual, mib, util, total = line.split(', ')
        apps = subprocess.check_output(smi+['--query-compute-apps=pid','--format=csv,noheader,nounits'], text=True).strip()
        if int(gpu)!=index or actual!=uuid or int(mib)>=1024 or int(util)!=0 or apps:
            raise SystemExit(f'设备准入失败 {line}, processes={apps}')
        out.append(dict(index=index, uuid=uuid, used_mib=int(mib), util=int(util), total_mib=int(total), processes=[]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['screen','confirm'])
    parser.add_argument('bs', type=int, choices=[4,8])
    parser.add_argument('--endpoint-check', action='store_true', help='测量窗口外验证真实模型WebSocket入口')
    parser.add_argument('--small-buckets', action='store_true', help='BS8通信分桶从500M改为50M元素')
    parser.add_argument('--training-check', action='store_true', help='窗口外核对实际跨轮更新及固定验证入口')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    ga = 16//args.bs
    lock = (ROOT/'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    assert all(row['status'] != 'running' for row in rows)
    remaining = 900 - sum(row['seconds'] for row in rows)
    assert not args.small_buckets or args.bs == 8
    candidates = {(row['bs'], row.get('small_buckets', False)) for row in rows} | {(args.bs, args.small_buckets)}
    assert len(candidates) <= 3, '最多3候选'
    label = f'{len(rows)+1:02d}-{args.phase}-bs{args.bs}-ga{ga}'
    bucket_config = REPO/'examples/assembly/train_files/zero2_bucket50m.json'
    if args.small_buckets:
        label += '-bucket50m'
    flags = ['--gpus','1,2','--config',str(CONFIG),'--data_root',DATA,'--batch_size',str(args.bs),
             '--gradient_accumulation_steps',str(ga),'--nccl_proto','auto','--gradient_checkpointing','true',
             '--max_steps','36725','--checkpoint_count','4','--run_root',str(ROOT),'--run_name',label,'--dry-run']
    launch = REPO/'scripts/train_assembly_fullbase_4gpu_bs8_lr1e-4.sh'
    if args.small_buckets:
        flags += ['--deepspeed_config', str(bucket_config)]
    rendered = subprocess.check_output(['bash',str(launch),*flags],text=True)
    cmd = shlex.split(next(x.removeprefix('训练命令：') for x in rendered.splitlines() if x.startswith('训练命令：')))
    idx = cmd.index(str(REPO/'scripts/assembly/train.py'))
    cmd[idx:idx+1] = [str(ROOT/'probe.py'), '--benchmark','--warmup_updates','2','--measure_updates','4' if args.phase=='screen' else '6']
    cmd = ['bash',str(REPO/'scripts/assembly/nccl_protocol.sh'),'auto',*cmd]
    env = os.environ.copy()
    env.update(ASSEMBLY_REPO=str(REPO), PATH=f"{BIN}:{env['PATH']}", PYTHONPATH=str(REPO),
               CUDA_VISIBLE_DEVICES=','.join(UUIDS), CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_HOME=str(BIN.parent),
               STARVLA_DISABLE_DEEPSPEED='0', ACCELERATE_USE_DEEPSPEED='true', ACCELERATE_MIXED_PRECISION='bf16',
               ACCELERATE_DEEPSPEED_ZERO_STAGE='2', ACCELERATE_GRADIENT_CLIPPING='1.0',
               ACCELERATE_GRADIENT_ACCUMULATION_STEPS=str(ga), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', PYTHONNOUSERSITE='1', WANDB_MODE='disabled', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', NO_ALBUMENTATIONS_UPDATE='1', TOKENIZERS_PARALLELISM='false',
               TUNE_PHASE=args.phase,TUNE_PROTO='auto',TUNE_GC='true', PYTHONUNBUFFERED='1')
    for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
        env.pop(key, None)
    env['TUNE_ENDPOINT_CHECK'] = '1' if args.endpoint_check else '0'
    env['TUNE_TRAINING_CHECK'] = '1' if args.training_check else '0'
    env.pop('ACCELERATE_DEEPSPEED_CONFIG_FILE', None)
    if args.small_buckets:
        env['ACCELERATE_DEEPSPEED_CONFIG_FILE'] = str(bucket_config)
    if args.dry_run:
        print(shlex.join(cmd))
        return
    assert remaining >= 85, f'预算不足 {remaining}s'
    assert not (ROOT/label).exists()
    devices = admission()
    seconds_limit = min(remaining-6, 240)
    sources = [CONFIG,ROOT/'probe.py',ROOT/'metrics.py',ROOT/'runner.py',launch,REPO/'scripts/assembly/train.py',REPO/'starVLA/training/train_starvla.py',REPO/'examples/assembly/weekend_dataset.py',REPO/'examples/assembly/weekend_reduced_dataset.py',REPO/'starVLA/weekend_layout.py',REPO/'examples/assembly/train_files/data_registry/data_config.py',ROOT/'endpoint_check.py',ROOT/'training_check.py',REPO.parent/'handoff/weekend41/server_s22_a36.py']
    row = dict(label=label, bs=args.bs, ga=ga, endpoint_check=args.endpoint_check, phase=args.phase, status='running', budget_seconds=900, admission=devices,
               started=time.time(), reserved_seconds=seconds_limit+5, command=cmd,
               sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    row['small_buckets'] = args.small_buckets
    row['training_check'] = args.training_check
    if args.small_buckets:
        row['sha256'][str(bucket_config)] = hashlib.sha256(bucket_config.read_bytes()).hexdigest()
    rows.append(row)
    atomic(LEDGER, rows)
    (ROOT/f'{label}.launch.txt').write_text(rendered)
    with (ROOT/f'{label}.log').open('x') as log:
        start=time.monotonic()
        rc=subprocess.run(['timeout','-k','4',str(seconds_limit),*cmd],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        elapsed=math.ceil(time.monotonic()-start)
    row.update(seconds=elapsed, gpu_minutes=elapsed/30, ended=time.time(), rc=rc,status='failed' if rc else 'completed')
    atomic(LEDGER, rows)
    if not rc:
        with (ROOT/f'{label}.metrics.log').open('w') as log:
            rc=subprocess.run([str(BIN/'python'),str(ROOT/'metrics.py'),str(ROOT/label)],stdout=log,stderr=subprocess.STDOUT).returncode
        row['runtime_gate'] = 'failed' if rc else 'passed'
        atomic(LEDGER, rows)
    print(label, 'exit',rc,'charged',elapsed,'seconds')
    sys.exit(rc)

if __name__=='__main__':
    main()
