"""比较两次四卡短测的同输入数值与完整更新速度；只读，不运行模型。

用法：python compare.py BASELINE_DIR CANDIDATE_DIR
阈值是保守筛查线，不是已校准的 BF16 等价证明或收敛验收。
"""
import argparse
import json
import math
import statistics
from pathlib import Path


TOLERANCES = {
    # abs_diff <= atol + rtol * max(abs(a), abs(b))
    'loss': {'atol': 1e-4, 'rtol': .005, 'large_rtol': .10},
    'grad_norm': {'atol': 1e-4, 'rtol': .02, 'large_rtol': .20},
    'master_delta': {'atol': 1e-8, 'rtol': .10, 'large_rtol': 1.0},
}


def read_run(directory, world_size, global_batch):
    directory = Path(directory)
    errors, missing = [], []
    ranks = {}
    for path in sorted(directory.glob('rank-*.json')):
        try:
            rank = int(path.stem.split('-')[-1])
            item = json.loads(path.read_text())
        except (ValueError, OSError) as exc:
            errors.append(f'{path.name}: {exc}')
            continue
        if item.get('rank', rank) != rank:
            errors.append(f'{path.name}: rank 字段与文件名不符')
        ranks[rank] = item
    if set(ranks) != set(range(world_size)):
        errors.append(f'rank 集合错误: {sorted(ranks)}，应为0..{world_size-1}')
    index = {}
    totals = {}
    for rank, item in ranks.items():
        if item.get('skipped_steps') != 0:
            errors.append(f'rank{rank}: skipped_steps 缺失或非零')
        by_update = {}
        for record in item.get('records', []):
            update = record.get('update')
            if not isinstance(update, int) or update < 1:
                errors.append(f'rank{rank}: 非法 update {update}')
                continue
            group = by_update.setdefault(update, [])
            index[(rank, update, len(group))] = record
            group.append(record)
            samples = record.get('samples')
            if not isinstance(samples, int) or samples <= 0:
                errors.append(f'rank{rank}/update{update}: 非法样本数')
            else:
                totals[update] = totals.get(update, 0) + samples
            try:
                if not math.isfinite(float(record['loss'])):
                    errors.append(f'rank{rank}/update{update}: 非有限loss')
                if not record['lr'] or not all(math.isfinite(float(v)) for v in record['lr']):
                    errors.append(f'rank{rank}/update{update}: LR非法')
                if record.get('sync') and not (math.isfinite(float(record['grad_norm'])) and record['grad_norm'] > 0):
                    errors.append(f'rank{rank}/update{update}: 同步更新梯度非法')
            except (KeyError, TypeError, ValueError):
                errors.append(f'rank{rank}/update{update}: 缺少数值字段')
            digest = record.get('input_sha256')
            if not isinstance(digest, str) or len(digest) != 64:
                missing.append(f'rank{rank}/update{update}: 无有效输入hash')
        expected = item.get('updates')
        if not isinstance(expected, int) or set(by_update) != set(range(1, expected + 1)):
            errors.append(f'rank{rank}: 更新覆盖范围与updates字段不符')
        for update, records in by_update.items():
            if sum(bool(r.get('sync')) for r in records) != 1 or not records[-1].get('sync'):
                errors.append(f'rank{rank}/update{update}: 同步边界不正确')
    for update, samples in totals.items():
        if samples != global_batch:
            errors.append(f'update{update}: 全局样本数{samples}不等于{global_batch}')
    return {'path': str(directory.resolve()), 'ranks': ranks, 'index': index,
            'errors': errors, 'missing_evidence': sorted(set(missing)), 'samples_per_update': totals}


def difference(pairs, kind):
    tolerance = TOLERANCES[kind]
    rows = []
    nonfinite = False
    for label, a, b in pairs:
        a, b = float(a), float(b)
        if not (math.isfinite(a) and math.isfinite(b)):
            nonfinite = True
            continue
        absolute = abs(a-b)
        scale = max(abs(a), abs(b))
        relative = absolute/max(scale, 1e-12)
        rows.append({'at': label, 'baseline': a, 'candidate': b,
                     'abs_diff': absolute, 'rel_diff': relative,
                     'warning': absolute > tolerance['atol'] + tolerance['rtol']*scale,
                     'large_difference': absolute > tolerance['atol'] + tolerance['large_rtol']*scale})
    if not rows:
        return {'status': 'inconclusive', 'count': 0, 'nonfinite': nonfinite}
    warnings = [r for r in rows if r['warning']]
    large = [r for r in rows if r['large_difference']]
    left_l2 = math.sqrt(sum(r['baseline']**2 for r in rows))
    right_l2 = math.sqrt(sum(r['candidate']**2 for r in rows))
    diff_l2 = math.sqrt(sum(r['abs_diff']**2 for r in rows))
    cosine = sum(r['baseline']*r['candidate'] for r in rows)/(left_l2*right_l2) if left_l2*right_l2 > 0 else None
    return {'status': 'nonfinite' if nonfinite else 'large_difference' if large else 'warning' if warnings else 'within_screening_band',
            'count': len(rows), 'nonfinite': nonfinite,
            'max_abs': max(rows, key=lambda r:r['abs_diff']),
            'max_relative': max(rows, key=lambda r:r['rel_diff']),
            'mean_abs_diff': statistics.mean(r['abs_diff'] for r in rows),
            'relative_l2': diff_l2/max(left_l2,right_l2,1e-12),
            'cosine_similarity': cosine,
            'warning_count': len(warnings), 'large_difference_count': len(large),
            'tolerance': tolerance}


def flatten(value, label=''):
    if isinstance(value, list):
        for i, item in enumerate(value):
            yield from flatten(item, f'{label}/{i}')
    else:
        yield label, value


def quantile(values, q):
    values = sorted(values)
    position = (len(values)-1)*q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high]-values[low])*(position-low)


def speed(run, fallback_warmup, global_batch):
    groups, windows, window_definitions = {}, [], set()
    sources = set()
    for rank, item in run['ranks'].items():
        warmup = item.get('warmup_updates', fallback_warmup)
        count = item.get('measure_updates', item.get('updates', 0)-warmup)
        window_definitions.add((warmup, count))
        by_update = {}
        update_records = item.get('update_records')
        if update_records:
            sources.add('update_records.host_s')
            for r in update_records:
                by_update[r['update']] = float(r['host_s'])
        else:
            sources.add('sum_microstep_total_s')
            for r in item.get('records', []):
                by_update[r['update']] = by_update.get(r['update'], 0) + float(r['total_s'])
        selected = {u:v for u,v in by_update.items() if warmup < u <= warmup+count}
        if set(selected) != set(range(warmup+1, warmup+count+1)) or not all(math.isfinite(v) and v > 0 for v in selected.values()):
            return {'status': 'inconclusive', 'reason': '测量窗口不完整或耗时非法'}
        groups[rank] = selected
        window = item.get('measurement_wall_s')
        if window is not None:
            windows.append(float(window))
    if not groups or len(window_definitions) != 1:
        return {'status': 'inconclusive', 'reason': '跨rank测量窗口不一致'}
    warmup, count = next(iter(window_definitions))
    if count <= 0:
        return {'status': 'inconclusive', 'reason': '无有效测量更新'}
    slowest = [max(g[u] for g in groups.values()) for u in range(warmup+1, warmup+count+1)]
    result = {'status': 'observed', 'source': sorted(sources), 'warmup_updates': warmup,
              'measure_updates': count, 'mean_s': statistics.mean(slowest),
              'p50_s': statistics.median(slowest), 'p95_s': quantile(slowest,.95),
              'cv': statistics.pstdev(slowest)/statistics.mean(slowest),
              'samples_s': global_batch*count/sum(slowest),
              'update_seconds_slowest_rank': slowest}
    if len(windows) == len(groups) and all(math.isfinite(v) and v > 0 for v in windows):
        result['window_wall_s_slowest_rank'] = max(windows)
        result['window_samples_s'] = global_batch*count/max(windows)
    return result


def compare(left_path, right_path, world_size=4, global_batch=32, fallback_warmup=1):
    left, right = [read_run(p, world_size, global_batch) for p in (left_path, right_path)]
    mismatches, missing, losses, norms, maxima, signed = [], [], [], [], [], []
    if set(left['index']) != set(right['index']):
        mismatches.append('rank/update/microstep集合不一致')
    for key in sorted(set(left['index']) & set(right['index'])):
        a, b = left['index'][key], right['index'][key]
        label = f'rank{key[0]}/update{key[1]}/micro{key[2]}'
        for field in ('samples', 'sync'):
            if a.get(field) != b.get(field):
                mismatches.append(f'{label}: {field}不一致')
        alr, blr = a.get('lr', []), b.get('lr', [])
        if len(alr) != len(blr) or not all(math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-15) for x,y in zip(alr,blr)):
            mismatches.append(f'{label}: LR不一致')
        matched = bool(a.get('input_sha256')) and a.get('input_sha256') == b.get('input_sha256')
        if not matched:
            mismatches.append(f'{label}: 输入hash不一致或缺失，不能按同输入比较')
        if 'input_sample_sha256' in a or 'input_sample_sha256' in b:
            if a.get('input_sample_sha256') != b.get('input_sample_sha256'):
                mismatches.append(f'{label}: 样本级hash/顺序不一致')
                matched = False
        if matched:
            if a.get('loss') is not None and b.get('loss') is not None:
                losses.append((label,a['loss'],b['loss']))
            if a.get('sync') and b.get('sync') and a.get('grad_norm') is not None and b.get('grad_norm') is not None:
                norms.append((label,a['grad_norm'],b['grad_norm']))
    for rank in sorted(set(left['ranks']) & set(right['ranks'])):
        a, b = left['ranks'][rank], right['ranks'][rank]
        ca, cb = a.get('actual_config', {}), b.get('actual_config', {})
        if not ca or not cb:
            missing.append(f'rank{rank}: 缺少actual_config，未证明训练语义一致')
        for field in ('seed', 'scheduler_steps', 'warmup_scheduler_steps', 'micro_batch',
                      'accumulation', 'world_size', 'effective_batch', 'deepspeed'):
            if field not in ca or field not in cb:
                missing.append(f'rank{rank}: 缺少actual_config.{field}')
            elif ca[field] != cb[field]:
                mismatches.append(f'rank{rank}: actual_config.{field}不一致')
        for label, config in [('baseline', ca), ('candidate', cb)]:
            if config.get('gradient_checkpointing_actual') != config.get('gradient_checkpointing_requested'):
                mismatches.append(f'{label}/rank{rank}: GC请求与实际状态不一致')
        if a.get('phase') != b.get('phase'):
            mismatches.append(f'rank{rank}: phase不同，诊断/确认不能混排')
        if a.get('master_group_numel') != b.get('master_group_numel'):
            mismatches.append(f'rank{rank}: FP32 master分片大小不同')
        for field in ('master_initial_sample_sha256', 'master_indices_sha256'):
            if field not in a or field not in b:
                missing.append(f'rank{rank}: 缺少{field}，未证明初值或取样坐标一致')
            elif a[field] != b[field]:
                mismatches.append(f'rank{rank}: {field}不一致')
        for field, pairs in [('master_sample_delta_max', maxima), ('master_sample_delta', signed)]:
            if field not in a or field not in b:
                missing.append(f'rank{rank}: 缺少{field}')
                continue
            af, bf = list(flatten(a[field])), list(flatten(b[field]))
            if [k for k,_ in af] != [k for k,_ in bf]:
                mismatches.append(f'rank{rank}: {field}形状不一致')
                continue
            pairs.extend((f'rank{rank}{k}',x,y) for (k,x),(_,y) in zip(af,bf))
    metrics = {'loss': difference(losses,'loss'), 'grad_norm': difference(norms,'grad_norm'),
               'master_delta_max_magnitude_only': difference(maxima,'master_delta'),
               'master_signed_delta': difference(signed,'master_delta')}
    missing += left['missing_evidence'] + right['missing_evidence']
    errors = {'baseline': left['errors'], 'candidate': right['errors']}
    finite_failure = any(v.get('nonfinite') for v in metrics.values())
    numerical_warning = any(v['status'] in ('warning','large_difference','nonfinite') for v in metrics.values())
    status = 'invalid' if any(errors.values()) or finite_failure else 'inconclusive' if mismatches or missing or numerical_warning else 'screening_passed'
    ls, rs = speed(left,fallback_warmup,global_batch), speed(right,fallback_warmup,global_batch)
    timing = {'baseline':ls,'candidate':rs}
    if ls.get('status') == rs.get('status') == 'observed':
        compatible = all(ls[k] == rs[k] for k in ('source','warmup_updates','measure_updates'))
        compatible = compatible and all(left['ranks'][rank].get('phase') == right['ranks'][rank].get('phase') for rank in set(left['ranks']) & set(right['ranks']))
        timing['same_window_and_timer'] = compatible
        if compatible:
            timing['mean_speedup'] = ls['mean_s']/rs['mean_s']
            timing['mean_time_reduction_pct'] = 100*(1-rs['mean_s']/ls['mean_s'])
            timing['p95_ratio'] = rs['p95_s']/ls['p95_s']
            if 'window_wall_s_slowest_rank' in ls and 'window_wall_s_slowest_rank' in rs:
                timing['window_speedup'] = ls['window_wall_s_slowest_rank']/rs['window_wall_s_slowest_rank']
                timing['window_time_reduction_pct'] = 100*(1-rs['window_wall_s_slowest_rank']/ls['window_wall_s_slowest_rank'])
    return {'baseline':left['path'],'candidate':right['path'],'status':status,
            'structural_errors':errors,'comparability_mismatches':mismatches,
            'missing_evidence':sorted(set(missing)),'numeric':metrics,'timing':timing,
            'limits':[
                '同输入loss/梯度差异仅在输入hash相同的记录上计算；hash只证明所记录输入，不证明RNG状态一致。',
                '阈值为保守预警线，未由本轮独立重复校准；超过阈值需复测，不能直接宣称发散。',
                'within_screening_band不证明差异来自BF16噪声；screening_passed也不证明最终收敛或生产可用。',
                'master_sample_delta_max只比较抽样更新幅度，不包含方向；有符号delta也是抽样，不代表全参数。',
                '单次速度对比不是显著性检验；输入不可比时速度数值不能用于有效候选排名。']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('--world-size',type=int,default=4)
    parser.add_argument('--global-batch',type=int,default=32)
    parser.add_argument('--warmup-updates',type=int,default=1,help='旧记录缺少窗口字段时使用')
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline,args.candidate,args.world_size,args.global_batch,args.warmup_updates),indent=2,ensure_ascii=False,allow_nan=False))


if __name__ == '__main__':
    main()
