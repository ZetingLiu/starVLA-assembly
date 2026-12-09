"""仅轮换当前新运行已成功发布的全量模型权重；不处理adapter或旧运行。"""
import json
import re
from pathlib import Path


def prune_full_checkpoints(output_dir, limit, protected_step=-1, finalized_step=None):
    root = Path(output_dir)
    if limit < 2:
        raise ValueError('完整权重上限至少为2，保护best和final')
    periodic = []
    for p in (root / 'checkpoints').glob('steps_*'):
        match = re.fullmatch(r'steps_(\d+)(?:_pytorch_model\.pt|_model\.safetensors)', p.name)
        if match and p.is_file() and p.stat().st_size > 0:
            periodic.append((int(match[1]), p))
    best = root / 'checkpoints/best_model.pt'
    best_present = best.is_file() and best.stat().st_size > 0
    final = root / 'final_model'
    final_present = any(p.is_file() and p.stat().st_size > 0 for p in
                        [final/'pytorch_model.pt', final/'model.safetensors'])
    fixed = int(best_present) + int(final_present)
    duplicate_steps = set()
    meta = best.with_suffix('.json')
    if best_present and meta.is_file():
        duplicate_steps.add(int(json.loads(meta.read_text())['step']))
    if final_present and finalized_step is not None:
        duplicate_steps.add(finalized_step)
    protected = [(step,p) for step,p in periodic if step == protected_step]
    if len(protected) + fixed > limit:
        raise ValueError('保护权重超过保留上限；未删除任何文件')
    eligible = sorted([(step,p) for step,p in periodic if step != protected_step], reverse=True)
    slots = limit - fixed - len(protected)
    keep = {p for _,p in protected}
    for step, p in eligible:
        if step not in duplicate_steps and slots > 0:
            keep.add(p)
            slots -= 1
    removed = []
    for _, p in periodic:
        if p not in keep:
            p.unlink()
            removed.append(str(p))
    return removed
