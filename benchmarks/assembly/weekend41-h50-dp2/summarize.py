"""汇总共享账本和双 rank 原始证据。"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    rows = read(ROOT/'ledger.json')
    result = []
    for row in rows:
        path = ROOT / row['label']
        if row.get('runtime_gate') != 'passed':
            continue
        m = read(path/'measured.json')
        ranks = []
        for i, device in enumerate(row['admission']):
            r = read(path/f'rank-{i}.json')
            assert 'GPU-'+r['gpu_uuid'] == device['uuid']
            assert r['device'] == i and r['dataset_counts'] == [98, 293794]
            records = [x for x in r['records'] if x['update']>r['warmup_updates']]
            stats = dict(gpu=device['index'], uuid=device['uuid'], pid=r['pid'], updates=r['updates'],
                         skipped=r['skipped_steps'], measured_samples=sum(x['samples'] for x in records),
                         allocated_gib=r['peak_allocated_gib'], reserved_gib=r['peak_reserved_gib'],
                         headroom_pct=100*(1-r['peak_reserved_gib']/(device['total_mib']/1024)),
                         window_s=r['measurement_wall_s'], micro_model_s=statistics.mean(x['model_s'] for x in records),
                         last_micro_model_s=statistics.mean(x['model_s'] for x in records if x['sync']),
                         micro_data_ms=statistics.mean(x['data_s'] for x in records)*1000,
                         sampled_master_delta_max=r['master_sample_delta_max'])
            ranks.append(stats)
        result.append(dict(label=row['label'],bs=row['bs'],ga=row['ga'],phase=row['phase'],seconds=row['seconds'],
                           measured_updates=m['measured_updates'],samples=m['measured_samples'],mean_s=m['step_s'],
                           p50_s=m['p50_s'],p95_s=m['p95_s'],cv=m['details']['host_cv'],samples_s=m['samples_s'],
                           micro_model_s=m['model_s'],micro_data_ms=m['details']['data_micro_mean_s']*1000,
                           measured_loss_range=m['details']['loss_range'],measured_grad_range=m['details']['grad_norm_range'],
                           slowest_window_gpu=max(ranks,key=lambda x:x['window_s'])['gpu'],
                           passes_headroom=all(r['headroom_pct']>=10 for r in ranks),per_gpu=ranks))
    seconds=sum(row.get('seconds',0) for row in rows)
    out=dict(settled=all(row['status']!='running' for row in rows),runs=result,seconds=seconds,
             gpu_minutes=seconds/30,limit_gpu_minutes=30)
    tmp=ROOT/'summary.tmp'
    tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(ROOT/'summary.json')
    for r in result:
        print(r['label'],*[f'{r[k]:.3f}' for k in ('mean_s','p50_s','p95_s','samples_s','micro_model_s','micro_data_ms','cv')],
              [(round(x['allocated_gib'],2),round(x['reserved_gib'],2),round(x['headroom_pct'],1)) for x in r['per_gpu']])
    print(seconds, 's',round(seconds/30,2),'GPU-min')

if __name__=='__main__':
    main()
