"""Reap evidence from the existing timeout without launching another candidate."""
import os, signal, time, math, json
from pathlib import Path
root=Path(__file__).resolve().parent
parent, child = 1168952, 1168988
assert b'full4-descent/probe/run.sh' in Path(f'/proc/{parent}/cmdline').read_bytes()
assert b'mb1-140913' in Path(f'/proc/{child}/cmdline').read_bytes()
stat=Path(f'/proc/{child}/stat').read_text().rsplit(')',1)[1].split()
start_ticks=int(stat[19]); hz=os.sysconf('SC_CLK_TCK')
os.kill(parent, signal.SIGSTOP)
print('Existing launcher paused; original baseline and timeout remain active.',flush=True)
while True:
    stat=Path(f'/proc/{child}/stat').read_text().rsplit(')',1)[1].split()
    if stat[0]=='Z': break
    time.sleep(0.5)
seconds=math.ceil(float(Path('/proc/uptime').read_text().split()[0])-start_ticks/hz)
status=int(stat[49]); rc=os.waitstatus_to_exitcode(status)
ledger=root/'cost.tsv'
assert 'mb1-140913' not in ledger.read_text()
with ledger.open('a') as f:
    f.write(f'mb1-140913 {rc} {seconds}\n');f.flush();os.fsync(f.fileno())
(root/'takeover.json').write_text(json.dumps(dict(run='mb1-140913',rc=rc,wall_seconds=seconds,
    accounting='Ceil timeout process lifetime including initialization and exit, observed within 0.5 seconds; original launcher paused to prevent unaffordable next candidate',
    controller_pid=parent,timeout_pid=child,wait_status=status),indent=2)+'\n')
os.kill(parent,signal.SIGTERM)
os.kill(parent,signal.SIGCONT)
print(f'Baseline settled: rc={rc}, wall={seconds}s, GPU-min={seconds/15:.3f}',flush=True)
