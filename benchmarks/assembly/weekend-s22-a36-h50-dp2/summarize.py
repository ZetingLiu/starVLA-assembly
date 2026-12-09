"""从原始rank、计时与账本生成结果，不修改实验通过状态。"""
import json
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent
ledger=json.loads((r/'ledger.json').read_text());rows=[]
for item in ledger:
 p=r/item['label'];m=json.loads((p/'measured.json').read_text());ranks=[json.loads((p/f'rank-{i}.json').read_text()) for i in (0,1)]
 for i,x in enumerate(ranks):assert x['gpu_uuid']==item['admission'][i]['uuid'].removeprefix('GPU-')
 assert m['valid'] and item['runtime_gate']=='passed'
 total=item['admission'][0]['total_mib']/1024
 rows.append(dict(label=item['label'],bs=item['bs'],ga=item['ga'],small_buckets=item.get('small_buckets',False),phase=item['phase'],mean_s=m['step_s'],p50_s=m['p50_s'],p95_s=m['p95_s'],samples_s=m['samples_s'],cv=m['details']['host_cv'],data_micro_ms=m['details']['data_micro_mean_s']*1000,model_micro_s=m['model_s'],slowest_rank=int(np.argmax(m['details']['per_rank_window_s'])),window_s=m['measurement_wall_s'],measured_samples=m['measured_samples'],peak_allocated_gib=[x['peak_allocated_gib'] for x in ranks],peak_reserved_gib=[x['peak_reserved_gib'] for x in ranks],reserved_headroom_fraction=[1-x['peak_reserved_gib']/total for x in ranks],runtime_pass=True,memory_gate_pass=all(x['peak_reserved_gib']<=.9*total for x in ranks),gpu_minutes=item['gpu_minutes'],charged_seconds=item['seconds']))
confirm=[x for x in rows if x['phase']=='confirm'];seconds=sum(x['charged_seconds'] for x in rows);eta_step=max(x['mean_s'] for x in confirm)
summary=dict(status='needs_validation',recommendation='本次速度参考BS8/GA2，原生分桶；所有候选未过10%显存余量门槛，未作长训批准',runs=rows,candidates=3,run_count=len(rows),gpu_minutes=seconds/30,budget_gpu_minutes=30,remaining_seconds=900-seconds,checkpoints_written=0,confirmation=dict(aggregate_samples_s=sum(x['measured_samples'] for x in confirm)/sum(x['window_s'] for x in confirm),aggregate_mean_s=sum(x['window_s'] for x in confirm)/12,relative_rate_range=max(x['samples_s'] for x in confirm)/min(x['samples_s'] for x in confirm)-1,eta_step_s=eta_step),plan=dict(gbs=32,max_optimizer_updates=36725,drawn_samples=36725*32,equivalent_epochs=36725*32/293794,validation_calls=78,checkpoints=[dict(step=s,draws=s*32,eta_training_hours=s*eta_step/3600) for s in (9182,18363,27544,36725)]))
assert seconds<=900 and len(rows)==5 and summary['candidates']<=3
(r/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='runs'},ensure_ascii=False,indent=2))
