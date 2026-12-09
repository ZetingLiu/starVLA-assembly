"""Restore a compact VLA checkpoint and infer actions from a real Piper sample."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from starVLA.dataloader.lerobot_datasets import get_vla_dataset
from starVLA.model.framework.base_framework import baseframework

parser = argparse.ArgumentParser()
parser.add_argument('checkpoint', type=Path)
args = parser.parse_args()
Accelerator()
model = baseframework.from_pretrained(str(args.checkpoint)).to('cuda').eval()
assert all(not p.requires_grad for p in model.qwen_vl_interface.parameters())
adapter_params = [p for name, p in model.named_parameters() if 'lora_B' in name]
assert adapter_params and any(torch.count_nonzero(p).item() > 0 for p in adapter_params)
run = args.checkpoint.parents[1]
cfg = OmegaConf.load(run / 'config.full.yaml')
dataset = get_vla_dataset(cfg.datasets.vla_data)
example = dataset[0]
result = model.predict_action([example])
actions = result['normalized_actions']
assert actions.shape == (1, 8, 7), actions.shape
assert np.isfinite(actions).all()
report = {'checkpoint': str(args.checkpoint), 'restore': 'passed',
          'trained_lora_weights': True, 'vlm_frozen_for_inference': True,
          'real_piper_sample_inference': 'passed', 'action_shape': list(actions.shape)}
(run / 'checkpoint-validation.json').write_text(json.dumps(report, indent=2) + '\n')
print('COMPACT_CHECKPOINT_RESTORE_INFERENCE_OK', json.dumps(report), flush=True)
