"""Audit completed four-rank probe windows; incomplete evidence never passes."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
summary = []
for label, rc, seconds in (x.split() for x in (root / 'cost.tsv').read_text().splitlines()):
    row = dict(run=label, rc=int(rc), wall_seconds=int(seconds), gpu_minutes=4*int(seconds)/60,
               status='incomplete', production_validated=False)
    summary.append(row)
    paths = sorted((root / label).glob('rank-*.json'))
    if [p.name for p in paths] != [f'rank-{i}.json' for i in range(4)] or int(rc):
        row['reason'] = 'Nonzero exit or missing rank records'
        continue
    ranks = [json.loads(p.read_text()) for p in paths]
    runtime = json.loads((root / label / 'runtime.json').read_text())
    mb, ga = runtime['micro_batch'], runtime['accumulation']
    assert runtime['world_size'] == 4 and mb*ga*4 == runtime['effective_batch'] == 32
    assert runtime['scheduler_steps'] == 24000 and runtime['seed'] == 42
    assert all(p['total'] == p['trainable'] for p in runtime['parameters'].values())
    elapsed, norms, rates, slowest = [], [], [], []
    for i in range(1, 13):
        group = [[r for r in rank['records'] if r['update'] == i] for rank in ranks]
        for records in group:
            assert len(records) == ga and all(r['samples'] == mb for r in records)
            assert sum(r['sync'] for r in records) == 1 and records[-1]['sync']
            assert all(np.isfinite(r['loss']) and r['total_s'] > 0 for r in records)
            assert all(len(r['input_sha256']) == 64 for r in records)
            assert np.isfinite(records[-1]['grad_norm']) and records[-1]['grad_norm'] > 0
            assert np.allclose(records[-1]['lr'], np.array([2e-6, 1e-4, 1e-5])*i/1000, rtol=1e-6, atol=1e-14)
        assert sum(r['samples'] for records in group for r in records) == 32
        if i > 4:
            times = [sum(r['total_s'] for r in records) for records in group]
            elapsed.append(max(times)); slowest.append(int(np.argmax(times)))
            norms.append([records[-1]['grad_norm'] for records in group])
            rates.append(group[0][-1]['lr'])
    assert all(x['updates'] == 12 and len(x['records']) == ga*12 for x in ranks)
    row.update(status='needs_validation', reason='Complete instrumented window; no parameter-delta proof, repeat, or uninstrumented confirmation',
        micro_batch=mb, accumulation=ga, mean=float(np.mean(elapsed)), p50=float(np.median(elapsed)),
        p95=float(np.quantile(elapsed,.95)), cv=float(np.std(elapsed)/np.mean(elapsed)),
        samples_s=256/sum(elapsed), peak_reserved_GiB=max(x['peak'] for x in ranks),
        peak_reserved_per_rank_GiB=[x['peak'] for x in ranks], updates=12,
        measured_samples=256, total_samples=384, update_seconds=elapsed, slowest_rank=slowest,
        lr=rates, norm=norms, trainable_parameters=sum(p['trainable'] for p in runtime['parameters'].values()),
        instrumentation='CPU input hashes and CUDA synchronization included; excludes between-microstep Python/logging overhead',
        input_identity='Per-microbatch hashes recorded; no cross-candidate or sample-order equivalence established')
(root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps([{k:v for k,v in row.items() if k not in ('lr','norm')} for row in summary], indent=2))
