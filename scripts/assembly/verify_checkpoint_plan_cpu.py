"""CPU验证实际Trainer保存hook：全程只写计划份数，best/final不复制。"""
import ast
import json
import os
import tempfile
import sys
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from starVLA.weekend_layout import reduced_layout

from scripts.assembly.checkpoint_plan import (
    checkpoint_path, finalize_planned_checkpoints, record_planned_checkpoint, validate_checkpoint_steps,
)


class Config(dict):
    __getattr__ = dict.__getitem__


def write_json(path, value):
    path.write_text(json.dumps(value))


class FakeBase:
    def _log_metrics(self, metrics):
        pass

    def _save_checkpoint(self):
        # 真实CPU序列化替代昂贵模型，记录物理写入次数。
        self.writes.append(self.completed_steps)
        path = checkpoint_path(self.output_path, self.completed_steps)
        torch.save({'weight': torch.tensor([self.completed_steps])}, path)

    def _save_initial_configs(self):
        self.config_saves += 1

    def _finalize_training(self):
        raise AssertionError('固定计划不应调用会额外保存final的原生finalize')


def load_actual_trainer():
    source = Path(__file__).with_name('train.py')
    tree = ast.parse(source.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'AssemblyTrainer')
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns = dict(native=SimpleNamespace(VLATrainer=FakeBase), full_training=True,
              reduced_layout=reduced_layout,
              args=SimpleNamespace(benchmark=False), np=np, time=time, json=json, os=os, write_json=write_json,
              torch=SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)))
    exec(compile(module, str(source), 'exec'), ns)
    return ns['AssemblyTrainer']


def verify_hooks(steps, end, eval_interval):
    with tempfile.TemporaryDirectory() as temp:
        cls = load_actual_trainer()
        obj = cls()
        obj.output_path = Path(temp)
        (obj.output_path/'checkpoints').mkdir()
        obj.checkpoint_steps = validate_checkpoint_steps(steps, end)
        obj.saved_checkpoint_steps = set()
        obj.config = Config(datasets=Config(vla_data={}), trainer=Config(eval_interval=eval_interval, logging_frequency=end+1, save_format='pt', keep_step=-1))
        obj.accelerator = SimpleNamespace(is_main_process=True, wait_for_everyone=lambda: None)
        obj.optimizer = SimpleNamespace(param_groups=[])
        obj.lr_scheduler = SimpleNamespace(get_last_lr=lambda: [])
        obj.start_clock = time.perf_counter()
        obj.vla_train_dataloader = [None]
        obj._wandb_enabled = True
        obj.writes = []
        obj.config_saves = 0
        obj.evaluated = []
        # 非保存步的更好指标，不能参与best的已保存权重选择。
        scores = {s: [3., 1., 4., 2.][i] for i, s in enumerate(steps)}
        def evaluate(metrics):
            obj.evaluated.append(obj.completed_steps)
            metrics['val/active_normalized_mae'] = scores.get(obj.completed_steps, 0.)
            return metrics
        obj.eval_action_model = evaluate
        for step in range(1, end+1):
            obj.completed_steps = step
            metrics = {}
            if step % eval_interval == 0:
                metrics = evaluate(metrics)
            obj._log_metrics(metrics)
            if step == 1:
                assert not list((obj.output_path/'checkpoints').iterdir())
            # 模拟原生周期保存，包含重复触发和非计划步骤；不得额外写入。
            if step % 1000 == 0 or step in steps:
                obj._save_checkpoint()
        obj._wandb_enabled = False
        obj._finalize_training()
        assert obj.writes == steps, obj.writes
        files = list((obj.output_path/'checkpoints').glob('*.pt'))
        physical = [p for p in files if not p.is_symlink()]
        assert len(physical) == len(steps)
        best = obj.output_path/'checkpoints/best_model.pt'
        final = obj.output_path/'final_model/pytorch_model.pt'
        assert best.is_symlink() and final.is_symlink()
        assert best.resolve() == checkpoint_path(obj.output_path, steps[1])
        assert final.resolve() == checkpoint_path(obj.output_path, steps[-1])
        assert torch.load(final, weights_only=True)['weight'].item() == end
        state = json.loads((obj.output_path/'checkpoint_plan.json').read_text())
        assert [entry['step'] for entry in state['saved']] == steps
        assert all(obj.evaluated.count(s) == 1 for s in steps)
        assert obj.config_saves == 1


def verify_failure():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); (root/'checkpoints').mkdir()
        torch.save({'weight': torch.tensor([6])}, checkpoint_path(root, 6))
        record_planned_checkpoint(root, 6, 3., [6,12,18,24])
        previous = (root/'checkpoints/best_model.pt').resolve()
        try:
            record_planned_checkpoint(root, 12, 1., [6,12,18,24])
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('未完成保存不能发布引用')
        assert (root/'checkpoints/best_model.pt').resolve() == previous
        try:
            finalize_planned_checkpoints(root, [6,12,18,24])
        except ValueError:
            pass
        else:
            raise AssertionError('计划未完成不能发布final')
        assert not (root/'final_model').exists()


if __name__ == '__main__':
    verify_hooks([6000,12000,18000,24000], 24000, 500)
    verify_hooks([8000,16000,24000], 24000, 500)
    verify_hooks([6,11,16,21], 21, 7)
    verify_failure()
    for invalid in [[], [6000,6000,24000], [12000,6000,24000], [6000,12000], [0,24000]]:
        try: validate_checkpoint_steps(invalid, 24000)
        except ValueError: pass
        else: raise AssertionError(invalid)
    evidence = dict(status='passed', verification_layer='CPU实际Trainer保存hook（AST加载，微型权重，替代模型/GPU/父类序列化）；真实四卡写盘尚未验证',
                    cases=['4 checkpoints at 6k/12k/18k/24k', '3 checkpoints at 8k/16k/24k',
                           'non-divisible validation schedule', 'no save at first step', 'no duplicate save',
                           'best from saved weights only', 'final symlink readable by torch.load',
                           'failed save preserves best', 'incomplete plan cannot finalize', 'invalid plans rejected'],
                    code_sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in
                                 [ROOT/'scripts/assembly/train.py', ROOT/'scripts/assembly/checkpoint_plan.py']})
    dest = ROOT/'benchmarks/assembly/full4-descent/checkpoint-hook-validation.json'
    dest.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    print('PASS：实际Trainer hook仅写4/3个计划checkpoint；首步不保存；best/final为可读取链接；非整除验证节点、重复触发与保存失败均通过。')
