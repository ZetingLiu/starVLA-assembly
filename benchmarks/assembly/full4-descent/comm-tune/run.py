"""四卡通信与重计算对照。所有模型进程共享 900 秒账本，从正式脚本解析训练参数。"""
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
REPO = ROOT.parents[3]
LAUNCHER = REPO / 'scripts/train_assembly_fullbase_4gpu_bs8_lr1e-4.sh'
PROTOCOL = REPO / 'scripts/assembly/nccl_protocol.sh'
PYTHON = '/home/hello/miniforge3/envs/starVLA/bin/python'
GPUS = '4,5,6,7'
LIMIT_SECONDS = 900


def commit(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def training_command(args, label):
    flags = ['--run_name', label, '--run_root', str(ROOT), '--gpus', GPUS,
             '--nccl_proto', args.protocol, '--gradient_checkpointing', args.gc, '--dry-run']
    rendered = subprocess.check_output(['bash', str(LAUNCHER), *flags], text=True)
    prefix = '训练命令：'
    line = next(x for x in rendered.splitlines() if x.startswith(prefix))
    cmd = shlex.split(line[len(prefix):])
    idx = cmd.index(str(REPO / 'scripts/assembly/train.py'))
    cmd[idx:idx+1] = [str(ROOT/'probe.py'), '--benchmark', '--warmup_updates', '2',
                      '--measure_updates', '6' if args.phase == 'screen' else '12']
    return ['bash', str(PROTOCOL), args.protocol, *cmd], rendered


def controlled_environment(args):
    """确定性控制只来自显式开关，不继承父shell可能残留的诊断设置。"""
    env = os.environ.copy()
    env.pop('ASSEMBLY_DETERMINISTIC', None)
    env.pop('CUBLAS_WORKSPACE_CONFIG', None)
    if args.deterministic_check:
        env.update(ASSEMBLY_DETERMINISTIC='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    bindir = Path(PYTHON).parent
    env.update(ASSEMBLY_REPO=str(REPO), PYTHONPATH=str(REPO), PATH=f"{bindir}:{env['PATH']}",
               CUDA_HOME=str(bindir.parent), CUDA_VISIBLE_DEVICES=GPUS, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               ACCELERATE_USE_DEEPSPEED='true', STARVLA_DISABLE_DEEPSPEED='0', ACCELERATE_MIXED_PRECISION='bf16',
               ACCELERATE_DEEPSPEED_ZERO_STAGE='2', ACCELERATE_DEEPSPEED_ZERO3_INIT='false',
               ACCELERATE_DEEPSPEED_GRADIENT_CLIPPING='1.0', ACCELERATE_GRADIENT_CLIPPING='1.0',
               ACCELERATE_GRADIENT_ACCUMULATION_STEPS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', PYTHONNOUSERSITE='1', WANDB_MODE='disabled', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', NO_ALBUMENTATIONS_UPDATE='1', TOKENIZERS_PARALLELISM='false',
               TUNE_PHASE=args.phase,TUNE_PROTO=args.protocol,TUNE_GC=args.gc)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['screen','confirm'])
    parser.add_argument('protocol', choices=['ll','auto'])
    parser.add_argument('gc', choices=['true','false'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--deterministic-check', action='store_true',
                        help='仅screen：在同一账本/配方内做确定性数值复核，不进入性能排名')
    args = parser.parse_args()
    if args.deterministic_check and args.phase != 'screen':
        parser.error('--deterministic-check 仅支持 screen，不允许用于无插桩性能确认')
    label_base = f'{args.phase}-{args.protocol}-gc-{args.gc}'
    if args.deterministic_check:
        label_base = 'diagnostic-deterministic-' + label_base
    env = controlled_environment(args)
    if args.dry_run:
        cmd, _ = training_command(args, label_base)
        controls = ['env', '-u', 'ASSEMBLY_DETERMINISTIC', '-u', 'CUBLAS_WORKSPACE_CONFIG']
        if args.deterministic_check:
            controls += ['ASSEMBLY_DETERMINISTIC=1', 'CUBLAS_WORKSPACE_CONFIG=:4096:8']
        print(shlex.join(controls + cmd))
        return
    lock = (ROOT/'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ledger = ROOT / 'ledger.json'
    rows = json.loads(ledger.read_text()) if ledger.exists() else []
    if any(r['status'] == 'running' for r in rows):
        raise SystemExit('存在未结算记录，先核对进程再继续')
    if len({(r['protocol'],r['gc']) for r in rows} | {(args.protocol,args.gc)}) > 3:
        raise SystemExit('三种配置已用满')
    remaining = LIMIT_SECONDS-sum(r['seconds'] for r in rows)
    minimum = 105 if args.phase == 'screen' else 135
    if remaining < minimum:
        raise SystemExit(f'预算余{remaining}秒，无法完成预定窗口')
    for dev in GPUS.split(','):
        smi = ['nvidia-smi','-i',dev]
        used = int(subprocess.check_output([*smi,'--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True))
        pids = subprocess.check_output([*smi,'--query-compute-apps=pid','--format=csv,noheader,nounits'], text=True).strip()
        if used >= 1024 or pids:
            raise SystemExit(f'GPU {dev} 已占用，不启动本次测试')
    repeat = 1 + sum(r['base'] == label_base for r in rows)
    label = f'{label_base}-r{repeat}'
    cmd, rendered = training_command(args, label)
    source_files = [LAUNCHER, PROTOCOL, ROOT/'run.py', ROOT/'probe.py', ROOT.parent/'recipe-bs8.yaml',
                    REPO/'scripts/assembly/train.py',REPO/'starVLA/training/train_starvla.py']
    timeout = min(remaining-5, 165 if args.phase == 'screen' else 210)
    row = dict(base=label_base, label=label, phase=args.phase, protocol=args.protocol, gc=args.gc,
               diagnostic_only=args.deterministic_check,
               deterministic_check=args.deterministic_check,
               performance_ranking_eligible=not args.deterministic_check,
               control_environment={k:env.get(k) for k in ('ASSEMBLY_DETERMINISTIC','CUBLAS_WORKSPACE_CONFIG')},
               ignored_inherited_controls={k:os.environ.get(k) for k in ('ASSEMBLY_DETERMINISTIC','CUBLAS_WORKSPACE_CONFIG')},
               budget_limit_seconds=LIMIT_SECONDS, gpu_devices=GPUS,
               started=time.time(), status='running', reserved_seconds=timeout+5, command=cmd,
               hashes={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    rows.append(row)
    (ROOT/f'{label}.launch.txt').write_text(rendered)
    commit(ledger, rows)
    print(f'START {label}, available {remaining}s, timeout {timeout}s',flush=True)
    with (ROOT/f'{label}.log').open('w') as log:
        start=time.monotonic()
        rc=subprocess.run(['timeout','-k','3',str(timeout),*cmd], env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT).returncode
        seconds=math.ceil(time.monotonic()-start)
    row.update(rc=rc, seconds=seconds, ended=time.time(),status='completed' if rc==0 else 'failed')
    commit(ledger,rows)
    print(f'END {label}, rc {rc}, charged {seconds}s',flush=True)
    if rc==0:
        subprocess.run([PYTHON,str(ROOT/'metrics.py'),str(ROOT/label)],check=True)
    sys.exit(rc)


if __name__=='__main__':
    main()
