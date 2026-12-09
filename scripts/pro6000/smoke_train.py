"""Run the production trainer while recording loss and CUDA memory evidence."""
import argparse
import json
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf
from starVLA.training import train_starvla
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args

parser = argparse.ArgumentParser()
parser.add_argument('--config_yaml', required=True)
args, overrides = parser.parse_known_args()
cfg = OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.from_dotlist(normalize_dotlist_args(overrides)))
cfg = apply_config_compat(cfg)
cfg.config_yaml = args.config_yaml
expected_accum = int(os.environ.get('ACCELERATE_GRADIENT_ACCUMULATION_STEPS', '1'))
assert train_starvla.accelerator.gradient_accumulation_steps == expected_accum
steps = []
original_step = train_starvla.VLATrainer._train_step

def measured_step(self, *args, **kwargs):
    metrics = original_step(self, *args, **kwargs)
    assert torch.isfinite(torch.tensor(metrics['action_dit_loss'])), metrics
    steps.append({
        'optimizer_step': self.completed_steps + 1,
        'sync_gradients': self.accelerator.sync_gradients,
        'action_dit_loss': metrics['action_dit_loss'],
    })
    return metrics

train_starvla.VLATrainer._train_step = measured_step
torch.cuda.reset_peak_memory_stats()
train_starvla.main(cfg)
assert len(steps) == cfg.trainer.max_train_steps * expected_accum, steps
assert sum(step['sync_gradients'] for step in steps) == cfg.trainer.max_train_steps
report = {
    'run_id': cfg.run_id,
    'rank': int(os.environ.get('LOCAL_RANK', '0')),
    'model': cfg.framework.qwenvl.base_vlm,
    'dataset': cfg.datasets.vla_data.data_mix,
    'batch_per_device': cfg.datasets.vla_data.per_device_batch_size,
    'gradient_accumulation': train_starvla.accelerator.gradient_accumulation_steps,
    'optimizer_steps': cfg.trainer.max_train_steps,
    'losses': steps,
    'gpu': torch.cuda.get_device_name(),
    'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
    'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3,
    'checkpoint': str(Path(cfg.run_root_dir) / cfg.run_id / 'final_model/vlm_lora_adapter'),
}
path = Path(cfg.run_root_dir) / cfg.run_id / f"smoke-rank{report['rank']}.json"
path.write_text(json.dumps(report, indent=2) + '\n')
print('PRO6000_TRAINING_SMOKE_OK', json.dumps(report), flush=True)
