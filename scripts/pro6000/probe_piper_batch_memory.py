"""Isolated single-GPU training-memory probe; never saves policy weights."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from omegaconf import OmegaConf

from starVLA.dataloader.lerobot_datasets import get_vla_dataset
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.model.modules.vlm.lora_utils import apply_lora_to_vlm_backbone
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, setup_optimizer_and_scheduler


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--batch-size", type=int, required=True)
parser.add_argument("--report", type=Path, required=True)
args = parser.parse_args()
cfg = apply_config_compat(OmegaConf.load("examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml"))
result = {"batch_size": args.batch_size, "world_size": 1, "optimizer_steps": 0,
          "note": "Isolated memory probe, no checkpoint written; not the production run."}
stage = "initialization"
try:
    dataset = get_vla_dataset(cfg.datasets.vla_data)
    # A few real observations repeated to the requested microbatch size.
    # Failure proves this size does not fit; success is not a worst-case bound.
    examples = [dataset[i] for i in range(4)]
    batch = [examples[i % len(examples)] for i in range(args.batch_size)]
    model = build_framework(cfg)
    model = TrainerUtils.freeze_backbones(model, cfg.trainer.freeze_modules)
    model, settings = apply_lora_to_vlm_backbone(model, cfg)
    cfg.trainer.freeze_modules = ""
    optimizer, scheduler = setup_optimizer_and_scheduler(model, cfg)
    model = model.to("cuda").train()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for iteration in range(2):
        optimizer.zero_grad(set_to_none=True)
        stage = f"forward_{iteration + 1}"
        print("PROBE_STAGE", stage, "batch", args.batch_size, flush=True)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(batch)["action_loss"]
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss: {loss}")
        stage = f"backward_{iteration + 1}"
        print("PROBE_STAGE", stage, flush=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.trainer.gradient_clipping)
        stage = f"optimizer_{iteration + 1}"
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        result["optimizer_steps"] += 1
        losses.append(float(loss.detach()))
        print("PROBE_ITERATION_OK", iteration + 1, "seconds", time.perf_counter() - started, flush=True)
    result.update(status="passed", losses=losses)
except torch.OutOfMemoryError as exc:
    result.update(status="cuda_out_of_memory", failed_stage=stage, error=str(exc))
finally:
    result.update(peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                  peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print("BATCH_MEMORY_PROBE", json.dumps(result), flush=True)
if result.get("status") != "passed":
    sys.exit(2)
