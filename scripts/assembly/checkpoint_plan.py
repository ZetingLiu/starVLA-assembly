"""固定保存节点：只发布计划内权重，best/final 只引用已有文件。"""
import json
import math
import os
from pathlib import Path


def validate_checkpoint_steps(steps, max_steps):
    """空配置沿用旧行为；显式计划必须递增、无重复并包含终点。"""
    if steps is None:
        return None
    values = list(steps)
    if not values or any(isinstance(s, bool) or not isinstance(s, int) for s in values):
        raise ValueError('checkpoint_steps 必须是非空整数列表')
    if values != sorted(set(values)) or values[0] <= 0 or values[-1] != max_steps:
        raise ValueError('checkpoint_steps 必须递增无重复且最后一步等于 max_train_steps')
    return tuple(values)


def checkpoint_path(output_dir, step, save_format='pt'):
    suffix = {'pt': '_pytorch_model.pt', 'safetensors': '_model.safetensors'}.get(save_format)
    if suffix is None:
        raise ValueError(f'固定保存计划不支持格式：{save_format}')
    return Path(output_dir) / 'checkpoints' / f'steps_{step}{suffix}'


def _json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def _reference(source, dest):
    """原子替换本次运行的链接，拒绝覆盖已有实体权重。"""
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f'已完成的 checkpoint 不存在或为空：{source}')
    if dest.exists() and not dest.is_symlink():
        raise FileExistsError(f'拒绝覆盖实体文件：{dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + '.link-tmp')
    if temp.is_symlink():
        temp.unlink()
    os.symlink(os.path.relpath(source, dest.parent), temp)
    os.replace(temp, dest)


def record_planned_checkpoint(output_dir, step, metric, steps, save_format='pt'):
    """在权重写成功后更新清单，best 只在这些已保存权重中选择。"""
    root = Path(output_dir)
    if step not in steps or not math.isfinite(metric):
        raise ValueError('保存节点或验证指标无效')
    source = checkpoint_path(root, step, save_format)
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    manifest = root / 'checkpoint_plan.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else dict(steps=list(steps), saved=[])
    if state['steps'] != list(steps):
        raise ValueError('不能改写已有运行的 checkpoint 计划')
    previous = [item for item in state['saved'] if item['step'] == step]
    if previous:
        raise ValueError(f'节点 {step} 已经记录，禁止重复保存')
    entry = dict(step=step, active_normalized_mae=metric, path=str(source.relative_to(root)))
    state['saved'].append(entry)
    best = min(state['saved'], key=lambda item: item['active_normalized_mae'])
    best_path = root / best['path']
    best_name = 'best_model.pt' if save_format == 'pt' else 'best_model.safetensors'
    _reference(best_path, root / 'checkpoints' / best_name)
    _json(root / 'checkpoints/best_model.json', best)
    state['best_step'] = best['step']
    _json(manifest, state)


def finalize_planned_checkpoints(output_dir, steps, save_format='pt'):
    """最后保存节点直接作为 final，禁止额外序列化一份权重。"""
    root = Path(output_dir)
    state = json.loads((root / 'checkpoint_plan.json').read_text())
    if state['steps'] != list(steps) or [x['step'] for x in state['saved']] != list(steps):
        raise ValueError('保存计划尚未完整执行，不能发布 final')
    source = checkpoint_path(root, steps[-1], save_format)
    name = 'pytorch_model.pt' if save_format == 'pt' else 'model.safetensors'
    _reference(source, root / 'final_model' / name)
    _json(root / 'final_model/checkpoint_reference.json', dict(step=steps[-1], path=str(source.relative_to(root))))
