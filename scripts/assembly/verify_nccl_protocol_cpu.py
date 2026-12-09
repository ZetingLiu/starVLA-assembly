"""不加载模型：验证正式启动器的协议参数及worker/短测共享环境入口。"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCH = ROOT/'scripts/train_assembly_fullbase_4gpu_bs8_lr1e-4.sh'
HELPER = ROOT/'scripts/assembly/nccl_protocol.sh'


def run(args, env=None):
    return subprocess.run(args, cwd='/tmp', env=env, capture_output=True, text=True)


if __name__ == '__main__':
    checks=[]
    inherited = os.environ.copy()
    inherited['NCCL_PROTO'] = 'Simple,LL'
    with tempfile.TemporaryDirectory() as directory:
        for mode in ['ll', 'auto']:
            output = Path(directory)/f'protocol-{mode}'
            result = run(['bash', str(LAUNCH), '--dry-run', '--nccl_proto', mode,
                          '--run_root', directory, '--run_name', output.name], inherited)
            assert result.returncode == 0, result.stderr
            assert not output.exists()
            assert f'NCCL协议：{mode}' in result.stdout
            assert 'VLM 梯度检查点：true' in result.stdout
            protocol_line = next(l for l in result.stdout.splitlines() if l.startswith('worker协议设置：')).split('：', 1)[1]
            # 执行实际dry-run给出的worker设置，继承一个强制协议后检查最终环境。
            command = protocol_line + '\nexec "$1" -c \'import os,json; print(json.dumps(os.environ.get("NCCL_PROTO")))\''
            result = run(['bash', '-c', command, 'protocol-test', sys.executable], inherited)
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout) == ('LL' if mode=='ll' else None)
            # 短测包装器采用同一helper，必须保留命令的参数边界。
            result = run(['bash', str(HELPER), mode, sys.executable, '-c',
                          'import os,json,sys; print(json.dumps([os.environ.get("NCCL_PROTO"),sys.argv[1:]]))',
                          'space token', 'literal-$()'], inherited)
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout) == [('LL' if mode=='ll' else None), ['space token', 'literal-$()']]
            checks.append(dict(mode=mode, dry_run='passed', worker_environment='passed', command_wrapper='passed'))
        invalid = run(['bash', str(LAUNCH), '--dry-run', '--nccl_proto', 'simple'], inherited)
        assert invalid.returncode == 2 and 'nccl_proto' in invalid.stderr
        invalid = run(['bash', str(HELPER), 'simple', sys.executable, '-c', 'raise Exception("must not execute")'], inherited)
        assert invalid.returncode == 2 and 'must not execute' not in invalid.stderr
        missing = run(['bash', str(LAUNCH), '--dry-run', '--nccl_proto'])
        assert missing.returncode == 2
        default = run(['bash', str(LAUNCH), '--dry-run', '--run_root', directory, '--run_name', 'default'])
        assert default.returncode == 0 and 'NCCL协议：ll' in default.stdout
    artifact = dict(status='passed', default_protocol='ll', default_gradient_checkpointing=True,
                    checks=checks, invalid_and_missing_arguments='rejected',
                    scope='实际启动器dry-run及worker同源环境设置；无GPU、tmux或W&B启动',
                    sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [LAUNCH, HELPER]})
    path=ROOT/'benchmarks/assembly/full4-descent/nccl-protocol-validation.json'
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2)+'\n')
    print('PASS：/tmp实际dry-run ll/auto、无效/缺值参数、默认LL与GC true；auto清除继承协议，ll设置LL；共享包装器保留参数边界。')
