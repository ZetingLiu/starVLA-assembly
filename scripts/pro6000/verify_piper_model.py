"""Load real QwenPI-v3 + LoRA and check one forward; no optimizer/training."""

import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from starVLA.dataloader.lerobot_datasets import get_vla_dataset
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.model.modules.vlm.lora_utils import apply_lora_to_vlm_backbone
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils


cfg = apply_config_compat(OmegaConf.load("examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml"))
model = build_framework(cfg)
model = TrainerUtils.freeze_backbones(model, cfg.trainer.freeze_modules)
model, settings = apply_lora_to_vlm_backbone(model, cfg)
assert settings.enabled and settings.r == 16 and settings.alpha == 32
groups = {}
for name, parameter in model.named_parameters():
    if name.startswith("qwen_vl_interface.") and parameter.requires_grad:
        assert "lora_" in name, name
    if parameter.requires_grad:
        prefix = name.split(".", 1)[0]
        groups[prefix] = groups.get(prefix, 0) + parameter.numel()
assert all(groups.get(name, 0) for name in ("qwen_vl_interface", "project_layers", "action_model")), groups

model = model.to("cuda").eval()
dataset = get_vla_dataset(cfg.datasets.vla_data)
sample = dataset[0]
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model([sample])["action_loss"]
assert torch.isfinite(loss).all(), loss
result = {"check": "real_model_forward_only", "action_loss": float(loss),
          "trainable_parameters": groups, "lora_rank": settings.r,
          "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 2**30,
          "batch_size_checked": 1, "optimizer_steps": 0,
          "note": "Does not establish batch32 training memory or multi-rank model training correctness."}
Path("/home/hello/vla/starVLA_setup/piper_model_check.json").write_text(json.dumps(result, indent=2))
print("MODEL_CHECK_OK", json.dumps(result), flush=True)
