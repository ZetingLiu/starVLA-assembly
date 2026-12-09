"""只读实验ledger，执行跨运行数值/完整性/重复噪声门禁，生成中文排行榜。"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2]


def write_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def numeric_close(value,reference,rtol,atol):
    try:
        v=np.asarray(value,dtype=float);r=np.asarray(reference,dtype=float)
        return v.shape==r.shape and bool(np.isfinite(v).all() and np.isfinite(r).all() and np.allclose(v,r,rtol=rtol,atol=atol))
    except (TypeError,ValueError):return False


def gpu_total_gib(identity):
    try:
        import io
        row=next(csv.DictReader(io.StringIO(identity['gpu'])))
        key=next(k for k in row if k.strip().startswith('memory.total'))
        return float(row[key].split()[0])/1024
    except (KeyError,StopIteration,ValueError):return None


def load(path):return json.loads(path.read_text()) if path.exists() else None


def flat(value,prefix=''):
    out={}
    for k,v in value.items():
        key=f'{prefix}.{k}' if prefix else k
        if isinstance(v,dict):out.update(flat(v,key))
        else:out[key]=v
    return out


def config_flat(path):return flat(yaml.safe_load(path.read_text())) if path.exists() else None


def check_run(run,root,reference,protocol):
    row={k:run.get(k) for k in ['name','candidate','gpu_seconds','status']};row['run_status']=row.pop('status');issues=[];failed=[]
    result=load(root/run['name']/'benchmark.json');identity=load(root/run['name']/'identity.json');runtime=load(root/run['name']/'runtime.json')
    if run.get('status')!='passed' or run.get('exit_code')!=0:failed.append('运行未成功结束')
    if not result or not identity or not runtime:issues.append('缺少benchmark/identity/runtime证据')
    records=(result or {}).get('records',[]);expected=int(protocol['warmup'])+int(protocol['measure'])
    if len(records)!=expected:failed.append('更新记录数不等于预设窗口')
    if not reference:issues.append('缺少baseline记录')
    refrecords=(reference or {}).get('records',[])
    for i,r in enumerate(records):
        required=['update','sync','loss','grad_norm','input_sha256','samples','data_s','model_s','total_s','lr']
        if any(k not in r or r[k] is None for k in required):issues.append(f'update{i+1}缺字段');continue
        if r['update']!=i+1 or not r['sync'] or r['samples']<=0 or r['total_s']<=0:failed.append(f'update{i+1}计数错误')
        if not all(np.isfinite(r[k]) for k in ['loss','grad_norm','data_s','model_s','total_s']):failed.append(f'update{i+1}非有限指标')
        if len(refrecords)>i:
            b=refrecords[i]
            if r['input_sha256']!=b.get('input_sha256'):failed.append(f'update{i+1}输入hash不匹配')
            if r['samples']!=b.get('samples') or r['sync']!=b.get('sync'):failed.append(f'update{i+1}实际样本/同步不匹配')
            if not numeric_close(r['lr'],b.get('lr'),0,0):failed.append(f'update{i+1}LR trace不匹配')
            for key,tol in [('loss',protocol['loss_tolerance']),('grad_norm',protocol['grad_tolerance'])]:
                if not numeric_close(r[key],b.get(key),tol['rtol'],tol['atol']):issues.append(f'update{i+1}{key}超预设严格容差')
    if result and result.get('scheduler_steps')!=protocol['schedule_steps']:failed.append('scheduler时域错误')
    if runtime and (runtime.get('world_size')!=1 or runtime.get('accumulation')!=1 or runtime.get('seed')!=protocol.get('seed',42)):failed.append('world_size/GA/seed错误')
    if result:
        selected=records[int(protocol['warmup']):]
        if len(selected)==protocol['measure'] and all('total_s' in r and 'samples' in r for r in selected):
            t=np.array([r['total_s'] for r in selected]);n=sum(r['samples'] for r in selected)
            row.update(mean_s=float(t.mean()),p50_s=float(np.median(t)),p95_s=float(np.quantile(t,.95)),cv=float(t.std()/t.mean()),samples_per_s=float(n/t.sum()),measure_samples=n)
            if not numeric_close(row['samples_per_s'],result.get('samples_per_s'),1e-8,1e-10):failed.append('聚合吞吐与原始计数不符')
        row.update(actions_per_s=result.get('actions_per_s'),peak_allocated_gib=result.get('peak_allocated_gib'),peak_reserved_gib=result.get('peak_reserved_gib'),mean_data_s=result.get('mean_data_s'))
    if runtime:row.update(micro_batch=runtime.get('micro_batch'),accumulation=runtime.get('accumulation'),world_size=runtime.get('world_size'),effective_batch=runtime.get('effective_batch'))
    total=gpu_total_gib(identity or {});row['gpu_total_gib']=total
    if total is None or row.get('peak_reserved_gib') is None:issues.append('缺少显存总量/峰值')
    else:
        row['memory_free_fraction']=1-row['peak_reserved_gib']/total
        if row['memory_free_fraction']<.10:failed.append('峰值reserved显存余量小于10%')
    row['correctness_status']='failed' if failed else ('needs_validation' if issues else 'passed')
    row['issues']=';'.join(failed+issues)
    return row,identity,runtime


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'benchmarks/assembly')
    p.add_argument('--baseline',default='mb16-workers2')
    p.add_argument('--p95-max-ratio',type=float,default=1.03,help='候选最差P95不得超过baseline最好P95的此倍数；默认1.03')
    p.add_argument('--identity-supplement',type=Path)
    p.add_argument('--source-review-json',type=Path,help='已审阅的源码差异及理由：文件路径到原因的JSON映射')
    p.add_argument('--extra-json',type=Path,help='补充计算路径梯度/更新验证证据，仅原样附报告，不自动提升状态')
    a=p.parse_args();ledger=load(a.root/'ledger.json');assert ledger,'无ledger'
    assert all(r.get('status')!='running' for r in ledger['runs']),'实验仍运行；本工具不修改活动ledger'
    protocol=ledger['protocol'];baseline=next((r for r in ledger['runs'] if r['candidate']==a.baseline),None);assert baseline,'找不到baseline'
    reference=load(a.root/baseline['name']/'benchmark.json');refid=load(a.root/baseline['name']/'identity.json') or {};rows=[];drifts={}
    refcfg=config_flat(a.root/baseline['name']/'config.full.yaml');reviews=load(a.source_review_json or a.root/'source_change_review.json') or {}
    config_differences={}
    for run in ledger['runs']:
        is_deterministic='-deterministic' in run['candidate']
        same_mode_ref_run=next((x for x in ledger['runs'] if x['candidate']==run['candidate']),baseline) if is_deterministic else baseline
        mode_reference=load(a.root/same_mode_ref_run['name']/'benchmark.json') if is_deterministic else reference
        row,identity,runtime=check_run(run,a.root,mode_reference,protocol)
        row['numeric_reference']=same_mode_ref_run['name']
        row['execution_mode']='deterministic_diagnostic' if is_deterministic else 'native_nondeterministic'
        # 即使执行模式不同，数据、LR和实际样本数必须仍与原基线相同。
        this_records=(load(a.root/run['name']/'benchmark.json') or {}).get('records',[])
        for step,base_step in zip(this_records,(reference or {}).get('records',[])):
            if step.get('input_sha256')!=base_step.get('input_sha256') or step.get('lr')!=base_step.get('lr') or step.get('samples')!=base_step.get('samples'):
                row['correctness_status']='failed';row['issues']+=';跨执行模式输入/LR/样本不匹配'
        if is_deterministic:
            rr=(mode_reference or {}).get('records',[])
            row['same_mode_loss_grad_exact']=len(this_records)==len(rr) and all(x.get('loss')==y.get('loss') and x.get('grad_norm')==y.get('grad_norm') for x,y in zip(this_records,rr))
            flags=(runtime or {}).get('execution_flags',(runtime or {}).get('determinism',{k:(runtime or {}).get(k) for k in ['deterministic_algorithms','cudnn_deterministic','cublas_workspace'] if k in (runtime or {})}))
            row['determinism_runtime_evidence']=json.dumps(flags,ensure_ascii=False)

        if identity:
            if identity.get('model_files')!=refid.get('model_files') or identity.get('data_split')!=refid.get('data_split'):
                row['correctness_status']='needs_validation';row['issues']+=';模型文件stat或数据split改变'
            # 比较模型/数据实现；测量包装器变化单独列出供审查，不能当作无变化。
            changed=[k for k in set(identity.get('source_sha256',{}))|set(refid.get('source_sha256',{})) if identity.get('source_sha256',{}).get(k)!=refid.get('source_sha256',{}).get(k)]
            if changed:drifts[run['name']]=changed
            unreviewed=[k for k in changed if (k.startswith('starVLA/') or k=='scripts/assembly/train.py') and k not in reviews]
            if unreviewed:
                if row['correctness_status']!='failed':row['correctness_status']='needs_validation'
                row['issues']+=';核心实现/训练入口身份变化需复核'
        cc=config_flat(a.root/run['name']/'config.full.yaml')
        if cc is None or refcfg is None:
            if row['correctness_status']!='failed':row['correctness_status']='needs_validation'
            row['issues']+=';缺少实际解析后配置'
        else:
            diff={k:{'baseline':refcfg.get(k),'current':cc.get(k)} for k in set(refcfg)|set(cc) if refcfg.get(k)!=cc.get(k)}
            config_differences[run['name']]=diff
            ignored={'run_id','run_root_dir','output_dir','config_yaml'}
            allowed={'trainer.gradient_checkpointing'} if '-nogc' in run['candidate'] else {'datasets.vla_data.num_workers'}
            bad=set(diff)-ignored-allowed
            if bad:
                if row['correctness_status']!='failed':row['correctness_status']='needs_validation'
                row['issues']+=';非搜索因素实际配置变化:'+','.join(sorted(bad))
        rows.append(row)
    base=[r for r in rows if r['candidate']==a.baseline and r['correctness_status']=='passed'];candidates=[]
    for name in dict.fromkeys(r['candidate'] for r in rows):
        rr=[r for r in rows if r['candidate']==name];passed=[r for r in rr if r['correctness_status']=='passed'];ok=len(passed)>=protocol.get('repeats',2) and len(passed)==len(rr)
        c={'candidate':name,'runs':len(rr),'valid_repeats':len(passed),'decision':'needs_validation','reason':'重复次数或正确性证据不足','production_recommendation':False}
        if any(r['correctness_status']=='failed' for r in rr):
            c.update(decision='rejected',reason='；'.join(r['issues'] for r in rr if r['correctness_status']=='failed')+'；已失败候选无需继续重复')
        if name==a.baseline and len(rr)>=protocol.get('repeats',2) and all(r['correctness_status']!='failed' for r in rr) and not ok:
            c.update(decision='retain_baseline_needs_validation',reason='原配方重复具有完整性能窗口，但预设严格数值门禁未通过；保留既有基线，不据此宣称新的优化通过')
        if ok:
            c.update(worst_samples_per_s=min(r['samples_per_s'] for r in passed),best_samples_per_s=max(r['samples_per_s'] for r in passed),worst_p95_s=max(r['p95_s'] for r in passed),min_memory_free_fraction=min(r['memory_free_fraction'] for r in passed))
            if '-deterministic' in name:
                exact=all(r.get('same_mode_loss_grad_exact') for r in passed)
                c.update(decision='deterministic_diagnostic',reason=('同确定性模式逐步loss/总梯度范数精确复现' if exact else '同确定性模式数值在预设容差内但未精确复现')+'；这是独立数值执行模式诊断，不自动替换生产基线',same_mode_exact=exact)
            elif name==a.baseline:c.update(decision='baseline',reason='有效独立重复，保留为对照')
            elif len(base)>=protocol.get('repeats',2):
                gain=c['worst_samples_per_s']/max(r['samples_per_s'] for r in base)-1
                p95_ratio=c['worst_p95_s']/min(r['p95_s'] for r in base)
                c.update(conservative_gain=gain,p95_ratio=p95_ratio)
                if gain>protocol.get('relative_noise_threshold',.03) and p95_ratio<=a.p95_max_ratio:c.update(decision='performance_candidate',reason='候选最差吞吐超过baseline最好3%，且P95/显存门禁通过；仍需无插桩及计算路径确认')
                else:c.update(decision='retain_baseline',reason='收益未超过3%噪声门槛或P95未通过')
        candidates.append(c)
    baseline_candidate=next(c for c in candidates if c['candidate']==a.baseline)
    preferred=a.baseline if baseline_candidate['decision'] in ['baseline','retain_baseline_needs_validation'] else None
    promoted=[c for c in candidates if c['decision']=='performance_candidate']
    if promoted:preferred=max(promoted,key=lambda c:c['worst_samples_per_s'])['candidate']
    supplement=load(a.identity_supplement or a.root/'identity_supplement.json')
    result={'baseline':a.baseline,'preferred_performance_candidate':preferred,'production_ready':False,'measurement_label':'加载+更新（含hash同步，排除日志）；不是完整训练wall吞吐','protocol':protocol,'p95_max_ratio':a.p95_max_ratio,'runs':rows,'candidates':candidates,'source_identity_changes':drifts,'source_change_reviews':reviews,'resolved_config_differences':config_differences,'identity_supplement_present':supplement is not None,'gpu_seconds_total':sum(float(r.get('gpu_seconds',0)) for r in ledger['runs']),'limitations':['loss/总梯度范数一致不证明梯度方向及参数更新一致；计算路径候选需额外组件或更新比对','带hash/同步插桩的排行榜需独立无插桩确认','短测不证明最终收敛，单卡排序不直接证明四卡最优；未搜索最大batch或LR收敛，不宣称全局最佳']}
    if a.extra_json:result['additional_evidence']={'path':str(a.extra_json),'content':load(a.extra_json)}
        # 输出逐步差异，区分初始前向一致与后续训练漂移。
    differences=[]
    for run in ledger['runs']:
        rr=(load(a.root/run['name']/'benchmark.json') or {}).get('records',[])
        for r,b in zip(rr,(reference or {}).get('records',[])):
            if all(r.get(k) is not None and b.get(k) is not None for k in ['loss','grad_norm']):
                differences.append({'run':run['name'],'update':r['update'],'comparison_scope':'cross_execution_mode_diagnostic' if '-deterministic' in run['candidate'] else 'same_native_mode','loss_delta':r['loss']-b['loss'],'grad_norm_delta':r['grad_norm']-b['grad_norm'],'grad_norm_relative_delta':abs(r['grad_norm']-b['grad_norm'])/max(abs(b['grad_norm']),1e-30),'same_input':r.get('input_sha256')==b.get('input_sha256'),'same_lr':r.get('lr')==b.get('lr')})
    if differences:
        with (a.root/'numeric_differences.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(differences[0]));w.writeheader();w.writerows(differences)
    result['strict_numeric_gate']='不放宽预设容差；原基线重复也有后续漂移时，标needs_validation，不能将候选偏差单独归因于新计算路径'
    diagnostics=[]
    for candidate in [c for c in candidates if '-deterministic' in c['candidate']]:
        runs=[r for r in ledger['runs'] if r['candidate']==candidate['candidate']]
        first=(load(a.root/runs[0]['name']/'benchmark.json') or {}).get('records',[])
        for run in runs[1:]:
            record=(load(a.root/run['name']/'benchmark.json') or {}).get('records',[])
            for x,y in zip(record,first):
                diagnostics.append({'reference':runs[0]['name'],'run':run['name'],'update':x['update'],'loss_delta':x['loss']-y['loss'],'grad_norm_delta':x['grad_norm']-y['grad_norm'],'same_input':x['input_sha256']==y['input_sha256'],'same_lr':x['lr']==y['lr']})
    result['deterministic_repeat_differences']=diagnostics
    result['deterministic_interpretation']='确定性模式与非确定性模式不能当成同一数值配置。若同det重复精确一致，仅支持未约束非确定性与原生漂移相关；不完成底层算子因果定位，也不代表原生配方无效。'
    write_json(a.root/'comparison.json',result)
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with (a.root/'comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    lines=['# Assembly ATTUNE 短测比较','',f'保留/性能候选：`{preferred}`。数值及生产证据以门禁状态为准；未接受新计算路径，无插桩正式运行确认另行记录。','',result['measurement_label']+'。mean/P50/P95基于预设8次测量更新，前4次warmup不计。动作计数来自完整16帧chunk，无padding。','',f'累计占用计费：{result["gpu_seconds_total"]/60:.3f} GPU-minutes（含初始化/失败）。','', '| 运行 | 门禁 | samples/s | mean / P50 / P95 秒 | 峰值allocated/reserved GiB | 余量 |','|---|---|---:|---|---|---|']
    for r in rows:
        fmt=lambda k:f'{r[k]:.4f}' if isinstance(r.get(k),(int,float)) else '缺失'
        lines.append(f'| {r["name"]} | {r["correctness_status"]} | {fmt("samples_per_s")} | {fmt("mean_s")} / {fmt("p50_s")} / {fmt("p95_s")} | {fmt("peak_allocated_gib")} / {fmt("peak_reserved_gib")} | {fmt("memory_free_fraction")} |')
    lines+=['','## 选择依据','']+[f'- `{c["candidate"]}`：{c["decision"]}；{c["reason"]}。' for c in candidates]
    lines+=['','## 数值重复性','', '预设容差保持不变。原基线独立重复也出现后续数值漂移时，严格数值门禁为 needs_validation，不自动放宽容差。所有逐step输入、LR、loss与梯度范数差异见 numeric_differences.csv；不能把候选差异单独归因于梯度检查点路径。']
    for run in ledger['runs']:
        dd=[d for d in differences if d['run']==run['name']]
        if run['name']!=baseline['name'] and dd:
            first_two=all(d['loss_delta']==0 for d in dd[:2])
            lines.append(f'- `{run["name"]}`：前两次loss精确复现={first_two}；后续最大loss绝对差 {max(abs(d["loss_delta"]) for d in dd):.9g}，最大梯度范数绝对差 {max(abs(d["grad_norm_delta"]) for d in dd):.9g}。BF16训练中观察到数值漂移，未进一步隔离底层非确定性来源。')
    if any('-deterministic' in c['candidate'] for c in candidates):
        lines+=['','## 确定性诊断','',result['deterministic_interpretation']]
        for c in candidates:
            if '-deterministic' in c['candidate']:lines.append('- '+c['candidate']+'：'+c['reason'])
        lines.append('- 同确定性模式逐步差异见 comparison.json deterministic_repeat_differences；numeric_differences.csv 中确定性运行对原生baseline的差异仅作跨模式诊断，不用于同配置门禁。')
    lines+=['','## 证据限制','']+['- '+s for s in result['limitations']]
    lines+=['- identity补充：'+('已提供；补充捕获时点与原始逐run identity需一起审阅。' if supplement else '尚未提供，不能作为完整可复用缓存身份。')]
    if drifts:lines+=['- 存在源码身份变化，具体文件见 comparison.json source_identity_changes；实际解析配置逐字段核对，排除运行路径与已声明搜索因素后必须一致。']
    lines += ['- 已复核源码差异 `'+k+'`：'+v for k,v in reviews.items()]
    for r in rows:
        if r['issues']:lines.append(f'- `{r["name"]}`：{r["issues"]}')
    (a.root/'COMPARISON.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'preferred_performance_candidate':preferred,'production_ready':False,'report':str(a.root/'COMPARISON.md')},ensure_ascii=False))
if __name__=='__main__':main()
