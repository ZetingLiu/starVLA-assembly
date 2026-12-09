"""校验双rank短测证据并汇总；用法：python metrics.py RUN_DIR。"""
import json
import math
import sys
from pathlib import Path
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def summarize(root):
    runtime = json.loads((root / 'runtime.json').read_text())
    ranks = [json.loads((root / f'rank-{i}.json').read_text()) for i in range(2)]
    require([r['rank'] for r in ranks] == list(range(2)), 'rank身份不全')
    phase = ranks[0]['phase']
    require(phase in ('screen', 'confirm'), '未知测量阶段')
    warmup, measured = 2, 4 if phase == 'screen' else 6
    mb, ga = runtime['micro_batch'], runtime['accumulation']
    require(runtime['world_size'] == 2 and runtime['effective_batch'] == mb * ga * 2 == 32, 'GBS不是32')
    require(runtime['seed'] == 42 and runtime['scheduler_steps'] == 36725, 'seed或scheduler时域变化')
    require(all(p['trainable'] == p['total'] for p in runtime['parameters'].values()), '未全参开放')
    configs = [r['actual_config'] for r in ranks]
    require(all(c == configs[0] for c in configs), '各rank实际配置不一致')
    cfg = configs[0]
    require(cfg['micro_batch'] == mb and cfg['accumulation'] == ga and cfg['world_size'] == 2, '实际batch配置不一致')
    require(cfg['gradient_checkpointing_requested'] == cfg['gradient_checkpointing_actual'], 'GC未实际生效')
    require(cfg['deepspeed']['zero_optimization']['stage'] == 2, '非ZeRO2')
    require(cfg['deepspeed']['bf16']['enabled'], '非BF16')
    require(cfg['deepspeed']['gradient_accumulation_steps'] == ga, '引擎GA不一致')
    require(cfg['warmup_scheduler_steps'] == 1000, 'LR warmup时域变化')
    if cfg.get('tune_proto') == 'll':
        require(cfg['nccl_environment'].get('NCCL_PROTO') == 'LL', 'LL请求未生效')
    elif cfg.get('tune_proto') == 'auto':
        require('NCCL_PROTO' not in cfg['nccl_environment'], 'auto仍强制NCCL_PROTO')
    if cfg.get('tune_gc') in ('true', 'false'):
        require(cfg['gradient_checkpointing_actual'] == (cfg['tune_gc'] == 'true'), 'GC请求不匹配')
    for rank in ranks:
        require(rank['phase'] == phase and rank['warmup_updates'] == warmup and rank['measure_updates'] == measured, '测量窗口不一致')
        require(rank['updates'] == warmup + measured and rank['skipped_steps'] == 0, '引擎更新数或跳步异常')
        require(len(rank['records']) == ga * (warmup + measured), 'microstep计数异常')
        require(len(rank['update_records']) == warmup + measured, 'update计数异常')
        require(finite_positive(rank['measurement_wall_s']), '窗口墙钟无效')
        require(len(rank['master_sample_delta_max']) == len(runtime['parameters']) and all(finite_positive(d) for d in rank['master_sample_delta_max']), 'FP32 master某组未证实抽样更新')
        require(rank['collective_check'] == {'torch.float32': [3.0, 6.0], 'torch.bfloat16': [3.0, 6.0]}, '小张量通信校验失败')
        require(all(finite_positive(rank[k]) for k in ('peak_allocated_gib', 'peak_reserved_gib')), '显存峰值无效')
    update_host, update_model, all_model, all_data, all_loss, all_norm = [], [], [], [], [], []
    for update in range(1, warmup + measured + 1):
        groups = [[r for r in rank['records'] if r['update'] == update] for rank in ranks]
        for records in groups:
            require(len(records) == ga and sum(r['sync'] for r in records) == 1 and records[-1]['sync'], '同步边界异常')
            require([r['engine_steps'] for r in records] == [update-1]*(ga-1) + [update], '引擎未在实际GA边界更新')
            for i, record in enumerate(records):
                expected_lr = np.array([2e-6, 1e-4, 1e-5]) * (update if i == ga-1 else update-1) / 1000
                require(np.allclose(record['lr'], expected_lr, rtol=1e-6, atol=1e-14), 'micro学习率边界异常')
                require(record['samples'] == mb and math.isfinite(record['loss']), '样本数或loss异常')
                require(all(finite_positive(record[k]) for k in ('total_s', 'model_s')), 'micro计时异常')
                require(math.isfinite(record['data_s']) and record['data_s'] >= 0, '数据计时异常')
                if phase == 'screen':
                    hashes = record['input_sample_sha256']
                    require(len(hashes) == mb and all(len(h) == 64 and all(c in '0123456789abcdef' for c in h) for h in hashes), '输入hash不全')
            require(finite_positive(records[-1]['grad_norm']), '梯度范数无效')
            expected = np.array([2e-6, 1e-4, 1e-5]) * update / 1000
            require(np.allclose(records[-1]['lr'], expected, rtol=1e-6, atol=1e-14), 'LR轨迹异常')
        require(sum(r['samples'] for group in groups for r in group) == 32, '实际全局样本数不是32')
        updates = [[r for r in rank['update_records'] if r['update'] == update] for rank in ranks]
        require(all(len(u) == 1 and finite_positive(u[0]['host_s']) and u[0]['samples'] == mb * ga for u in updates), '更新计时或样本异常')
        if update > warmup:
            update_host.append(max(u[0]['host_s'] for u in updates))
            update_model.append(max(u[0]['model_s'] for u in updates))
            all_model.extend(r['model_s'] for g in groups for r in g)
            all_data.extend(r['data_s'] for g in groups for r in g)
            all_loss.extend(r['loss'] for g in groups for r in g)
            all_norm.extend(g[-1]['grad_norm'] for g in groups)
    wall = max(r['measurement_wall_s'] for r in ranks)
    return dict(valid=True, phase=phase, step_s=wall / measured,
        model_s=float(np.mean(all_model)), model_update_s=float(np.mean(update_model)),
        p50_s=float(np.median(update_host)), p95_s=float(np.quantile(update_host, .95)),
        samples_s=(32 * measured) / wall, measurement_wall_s=wall,
        peak_reserved_gib=max(r['peak_reserved_gib'] for r in ranks),
        peak_allocated_gib=max(r['peak_allocated_gib'] for r in ranks),
        measured_updates=measured, measured_samples=32 * measured,
        micro_batch=mb, accumulation=ga, warmup_updates=warmup, actual_config=cfg,
        runtime_gate='双rank计数/LR/有限数值/FP32主权重抽样更新/小张量通信通过',
        production_validated=False,
        shortcomings=['不含正式验证和保存路径', 'FP32权重为抽样更新证据，不是每个参数逐元素证明',
            '单次短窗口，P95为各更新host计时的插值统计，confirm无逐更新设备同步，不能解释为精确GPU尾延迟',
            '跨配置输入与数值等价需另由compare.py验证，未包含收敛或闭环成功率'],
        instrumentation='screen含逐样本哈希和每micro显式CUDA同步' if phase == 'screen' else 'confirm无输入哈希及额外逐microCUDA同步；保留正式计算和原有loss/grad同步，窗口边界同步',
        details=dict(update_host_s=update_host, update_model_s=update_model,
            model_micro_s=all_model, data_micro_mean_s=float(np.mean(all_data)),
            host_cv=float(np.std(update_host) / np.mean(update_host)),
            loss_range=[min(all_loss), max(all_loss)], grad_norm_range=[min(all_norm), max(all_norm)],
            per_rank_window_s=[r['measurement_wall_s'] for r in ranks],
            master_sample_delta_max=[r['master_sample_delta_max'] for r in ranks]))


def main():
    root = Path(sys.argv[1]).resolve()
    try:
        result = summarize(root)
    except (ValueError, AssertionError, KeyError, FileNotFoundError, TypeError) as exc:
        result = dict(valid=False, error=str(exc))
        code = 1
    else:
        code = 0
    target = root / 'measured.json'
    tmp = target.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(target)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
