import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
rows=[]
for run in json.loads((root/'ledger.json').read_text()):
 row={k:run[k] for k in ['run','mb','ga','status','seconds']};row['gpu_minutes']=run['seconds']/15;rows.append(row)
 if run.get('rc')!=0: continue
 ranks=[json.loads((root/run['run']/f'rank-{i}.json').read_text()) for i in range(4)]
 runtime=json.loads((root/run['run']/'runtime.json').read_text())
 assert runtime['world_size']==4 and runtime['effective_batch']==32
 assert runtime['micro_batch']==run['mb'] and runtime['accumulation']==run['ga']
 assert runtime['scheduler_steps']==24000 and runtime['seed']==42
 assert all(g['trainable']==g['total'] for g in runtime['parameters'].values())
 assert [r['rank'] for r in ranks]==list(range(4))
 elapsed=[];micro=[];data=[];loss=[];norm=[];boundary=[]
 for rank in ranks:
  assert rank['updates']==4 and not rank['skipped_steps']
  assert len(rank['records'])==run['ga']*4
  assert all(np.isfinite(rank['master_sample_delta_max']))
  assert all(np.isfinite(r['total_s']) and r['total_s']>0 and np.isfinite(r['model_s']) and r['model_s']>0 for r in rank['records'])
 for i in range(1,5):
  groups=[[r for r in rank['records'] if r['update']==i] for rank in ranks]
  for records in groups:
   assert len(records)==run['ga'] and sum(r['sync'] for r in records)==1 and records[-1]['sync']
   assert all(r['samples']==run['mb'] and np.isfinite(r['loss']) for r in records)
   assert np.isfinite(records[-1]['grad_norm']) and records[-1]['grad_norm']>0
   assert np.allclose(records[-1]['lr'],np.array([2e-6,1e-4,1e-5])*i/1000,rtol=1e-6,atol=1e-14)
  assert sum(r['samples'] for g in groups for r in g)==32
  if i>1:
   elapsed.append(max(sum(r['total_s'] for r in g) for g in groups))
   micro.extend(r['model_s'] for g in groups for r in g)
   data.extend(r['data_s'] for g in groups for r in g)
   loss.extend(r['loss'] for g in groups for r in g)
   norm.extend(g[-1]['grad_norm'] for g in groups)
   boundary.extend(g[-1]['model_s'] for g in groups)
 delta=[r['master_sample_delta_max'] for r in ranks]
 updated=all(v>0 for rank in delta for v in rank)
 row.update(mean_s=float(np.mean(elapsed)),p50_s=float(np.median(elapsed)),p95_s=float(np.quantile(elapsed,.95)),
  cv=float(np.std(elapsed)/np.mean(elapsed)),samples_s=96/sum(elapsed),model_micro_mean_s=float(np.mean(micro)),model_boundary_mean_s=float(np.mean(boundary)),
  data_micro_mean_s=float(np.mean(data)),peak_allocated_gib=max(r['peak_allocated_gib'] for r in ranks),
  peak_reserved_gib=max(r['peak_reserved_gib'] for r in ranks),loss_range=[min(loss),max(loss)],norm_range=[min(norm),max(norm)],
  master_sample_delta_max=delta,measured_samples=96,updates=4,sampled_master_groups_updated=updated, gate=('runtime_passed' if updated else 'needs_validation_zero_sample_delta')+'; cross-batch input/numeric equivalence not established')
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
