# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
import json
import os
import time
import warnings
from pathlib import Path

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist

# NPU support: import torch_npu and enable automatic CUDA→NPU mapping.
# On GPU-only environments this is a no-op (ImportError is silently ignored).
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass
else:
    # After transfer_to_npu wraps torch.autocast (cuda->npu), re-apply the dtype
    # shim as the outermost wrapper. See scripts/sitecustomize.py and NPU_ADAPTATION.md.
    from starVLA.training.trainer_utils.npu_shims import apply_npu_fp16_autocast_shim

    apply_npu_fp16_autocast_shim()

import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.model.modules.vlm.lora_utils import (
    apply_lora_to_vlm_backbone,
    get_lora_settings,
    save_vlm_lora_adapter,
)
from starVLA.model.modules.vlm.lora_checkpoint import (
    load_checkpoint_weights,
    prepare_lora_checkpoint,
    reloads_vlm,
    restore_compact_base,
    save_compact_lora_checkpoint,
    validate_loaded_adapter,
)
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import (
    TrainerUtils,
    normalize_dotlist_args,
    setup_optimizer_and_scheduler,
)

deepspeed_plugin = None if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1" else DeepSpeedPlugin()
# Interleaved QwenPI_v3 blocks leave some projectors/state-encoder parameters
# unused. Native DDP must discover those parameters to finish gradient reduction.
ddp_kwargs = []
if os.environ.get("STARVLA_DDP_FIND_UNUSED_PARAMETERS") == "1":
    ddp_kwargs.append(DistributedDataParallelKwargs(find_unused_parameters=True))
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin, kwargs_handlers=ddp_kwargs)
accelerator.print(accelerator.state)


def _unwrap_model(accelerator, model):
    """Avoid importing a broken optional DeepSpeed install in single-GPU mode."""
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return model.module if hasattr(model, "module") else model
    return accelerator.unwrap_model(model)


def _get_state_dict(accelerator, model):
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return _unwrap_model(accelerator, model).state_dict()
    return accelerator.get_state_dict(model)


def _strip_lora_module_from_freeze_modules(freeze_modules, module_path):
    """Keep LoRA adapter params trainable when the base VLM module is frozen."""
    if not isinstance(freeze_modules, str) or not freeze_modules.strip():
        return freeze_modules

    top_level_module = module_path.split(".", 1)[0]
    keep_patterns = []
    for pattern in freeze_modules.split(","):
        pattern = pattern.strip()
        if not pattern:
            continue
        if pattern == top_level_module or pattern.startswith(f"{top_level_module}."):
            continue
        keep_patterns.append(pattern)
    return ",".join(keep_patterns)


# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def load_fast_tokenizer():
    return AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()
    return vla_train_dataloader


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        self.lora_settings = get_lora_settings(cfg)
        self._deferred_lora_checkpoint_load = None

        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # Save config snapshots upfront so that even if a later setup step
        # (ckpt load / DeepSpeed init / dataloader build) crashes, the
        # produced run dir is still introspectable / from_pretrained-able.
        self._save_initial_configs()

        self._init_checkpointing()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)

        # LoRA (opt-in): wrap the VLM backbone AFTER freezing and BEFORE
        # accelerator.prepare, so PEFT adapter params are visible to optimizer setup.
        self.model, self.lora_settings = apply_lora_to_vlm_backbone(
            self.model, self.config, logger=logger
        )
        self._load_deferred_lora_checkpoint()
        # Persist the adapter's actual PEFT structure and any frozen-base
        # checkpoint dependency before training can produce weight files.
        if self.lora_settings.enabled:
            self._save_initial_configs()
        if self.lora_settings.enabled:
            optimizer_freeze_modules = _strip_lora_module_from_freeze_modules(
                freeze_modules or "",
                self.lora_settings.module_path,
            )
            if optimizer_freeze_modules != (freeze_modules or ""):
                logger.info(
                    "Ignoring VLM backbone freeze pattern while rebuilding the LoRA optimizer; "
                    "PEFT keeps the base VLM weights frozen and exposes adapter parameters."
                )
                self.config.trainer.freeze_modules = optimizer_freeze_modules
            self.optimizer, self.lr_scheduler = setup_optimizer_and_scheduler(
                model=self.model, cfg=self.config
            )

        self._adjust_lr_scheduler_for_resume()
        # Hugging Face from_pretrained() leaves the VLM in eval mode.
        # Recursively enable training so LoRA dropout and the configured
        # non-reentrant VLM gradient checkpointing are actually used.
        self.model.train()
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        self._init_wandb()

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases (best-effort; must not block training)."""
        self._wandb_enabled = False
        if os.environ.get("WANDB_MODE") == "disabled" or os.environ.get("WANDB_DISABLED", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            self.accelerator.wait_for_everyone()
            return
        if self.accelerator.is_main_process:
            try:
                wandb.init(
                    name=self.config.run_id,
                    dir=os.path.join(self.config.output_dir, "wandb"),
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    group="vla-train",
                )
                self._wandb_enabled = True
            except Exception as exc:
                logger.warning(f"W&B init failed; continuing without W&B: {exc}")
                self._wandb_enabled = False
        # Rendezvous after rank-0 W&B init. Otherwise a slow or failing init on
        # rank 0 lets the other ranks reach the first collective alone and
        # eventually hit an NCCL watchdog timeout.
        self.accelerator.wait_for_everyone()

    def _save_initial_configs(self):
        """Save full config and training script at the very start of training."""
        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.output_dir)

        # 1. Save config.full.yaml — the complete merged config (all parameters)
        if isinstance(self.config, AccessTrackedConfig):
            full_cfg = self.config.unwrap()
        else:
            full_cfg = self.config
        full_yaml_path = output_dir / "config.full.yaml"
        OmegaConf.save(full_cfg, full_yaml_path, resolve=True)
        logger.info(f"📝 Full config saved at {full_yaml_path}")

        # 2. Save config.yaml — accessed-only snapshot (will be updated at checkpoints)
        if isinstance(self.config, AccessTrackedConfig):
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved at {output_dir / 'config.yaml'}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                if not self._defer_lora_checkpoint_load_if_needed(
                    self.resume_from_checkpoint, reload_modules=None
                ):
                    self.model = self.load_pretrained_backbones(
                        self.model, self.resume_from_checkpoint, reload_modules=None
                    )
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            if not self._defer_lora_checkpoint_load_if_needed(pretrained_checkpoint, reload_modules=reload_modules):
                self.model = self.load_pretrained_backbones(
                    self.model, pretrained_checkpoint, reload_modules=reload_modules
                )
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _defer_lora_checkpoint_load_if_needed(self, checkpoint_path, reload_modules):
        """Load plain weights before wrapping, and defer PEFT-shaped weights."""
        settings = get_lora_settings(self.config)
        if not settings.enabled:
            return False
        checkpoint = prepare_lora_checkpoint(
            self.config, checkpoint_path, is_trainable=True, reload_modules=reload_modules
        )
        if checkpoint.compact and reloads_vlm(reload_modules, settings.module_path):
            restore_compact_base(self.model, self.config)
        if checkpoint.wrap_before_load:
            self._deferred_lora_checkpoint_load = (checkpoint, reload_modules)
        else:
            load_checkpoint_weights(self.model, checkpoint.state_dict, reload_modules=reload_modules)
        return True

    def _load_deferred_lora_checkpoint(self):
        if self._deferred_lora_checkpoint_load is None:
            return

        checkpoint, reload_modules = self._deferred_lora_checkpoint_load
        if checkpoint.adapter_dir is not None:
            validate_loaded_adapter(self.model, self.config, checkpoint.adapter_dir)
        load_checkpoint_weights(
            self.model,
            checkpoint.state_dict,
            reload_modules=reload_modules,
            omitted_prefix=self.lora_settings.module_path + "." if checkpoint.compact else None,
        )
        self._deferred_lora_checkpoint_load = None
        logger.info("Restored VLM LoRA and requested action/projector weights.")

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            # This deliberately reconstructs scheduler state without replaying
            # optimizer updates. PyTorch's ordering warning is not applicable
            # to this state-recovery loop.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Detected call of `lr_scheduler.step\(\)` before `optimizer.step\(\)`",
                )
                for _ in range(self.completed_steps):
                    self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save current training state."""
        # All ranks participate when the distributed backend needs to gather.
        state_dict = _get_state_dict(self.accelerator, self.model)
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")

            if self._should_save_full_checkpoint():
                if save_format == "safetensors":
                    from safetensors.torch import save_file

                    save_file(state_dict, checkpoint_path + "_model.safetensors")
                elif save_format == "pt":
                    torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
                else:
                    raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            else:
                logger.info("Saving compact VLA checkpoint (LoRA + all non-VLM weights).")
            self._save_lora_adapter(f"{checkpoint_path}_{self.lora_settings.adapter_dir_name}", state_dict)

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            self._save_initial_configs()

        self.accelerator.wait_for_everyone()

    def _should_save_full_checkpoint(self) -> bool:
        return not (self.lora_settings.enabled and self.lora_settings.save_adapter_only)

    def _save_lora_adapter(self, adapter_dir, state_dict):
        if not self.lora_settings.enabled:
            return
        unwrapped_model = _unwrap_model(self.accelerator, self.model)
        if self.lora_settings.save_adapter_only:
            save_compact_lora_checkpoint(unwrapped_model, adapter_dir, self.lora_settings, state_dict)
            logger.info(f"Compact VLA checkpoint saved at {adapter_dir}")
            return
        save_vlm_lora_adapter(
            unwrapped_model,
            adapter_dir,
            adapter_name=self.lora_settings.adapter_name,
            module_path=self.lora_settings.module_path,
            state_dict=state_dict,
        )
        logger.info(f"LoRA adapter saved at {adapter_dir}")

    def _log_metrics(self, metrics):
        """Record training metrics."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        if (self.completed_steps == 1 or self.completed_steps % self.config.trainer.logging_frequency == 0) and rank == 0:
            last_lrs = self.lr_scheduler.get_last_lr()
            for i, group in enumerate(self.optimizer.param_groups):
                group_name = group.get("name", str(i))
                metrics[f"learning_rate/{group_name}"] = last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
            metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
            if getattr(self, "_wandb_enabled", False):
                try:
                    wandb.log(metrics, step=self.completed_steps)
                except Exception as exc:
                    self._wandb_enabled = False
                    logger.warning(f"W&B log failed; disabling W&B: {exc}")
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        return batch_vla

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

                if self.accelerator.is_local_main_process:
                    progress_bar.set_postfix(
                        {
                            "data_times": f"{t_end_data - t_start_data:.3f}",
                            "model_times": f"{t_end_model - t_start_model:.3f}",
                        }
                    )

                if self.completed_steps % self.config.trainer.eval_interval == 0:
                    step_metrics = self.eval_action_model(step_metrics)

                step_metrics["timing/data"] = t_end_data - t_start_data
                step_metrics["timing/model"] = t_end_model - t_start_model
                self._log_metrics(step_metrics)

                if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                    self._save_checkpoint()

                if self.completed_steps >= self.config.trainer.max_train_steps:
                    break

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None) -> float:
        """Run simple action-eval on current batch and attach score to metrics."""
        examples = self._get_next_batch()
        actions = [example["action"] for example in examples]
        was_training = self.model.training
        self.model.eval()
        try:
            output_dict = _unwrap_model(self.accelerator, self.model).predict_action(
                examples=examples, use_ddim=True, num_ddim_steps=20
            )
        finally:
            self.model.train(was_training)

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            step_metrics["eval/action_l2"] = score / num_pots

        del examples
        if dist.is_initialized():
            dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        with self.accelerator.accumulate(self.model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = action_loss

            self.accelerator.backward(total_loss)

            if self.accelerator.sync_gradients and self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            self.optimizer.step()
            # Only step the LR scheduler when gradients are actually synced
            # (i.e., not mid-accumulation). Without this guard the scheduler
            # runs gradient_accumulation_steps times faster than intended,
            # causing warmup to end too early and cosine decay to bottom out
            # at min_lr well before max_train_steps is reached.
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()
            # AcceleratedOptimizer defers step/zero_grad until sync_gradients.
            # Clear AFTER the update; clearing at the start of its last
            # microbatch discards every earlier accumulated gradient.
            self.optimizer.zero_grad()

        return {
            "action_dit_loss": action_loss.item(),
        }

    def _finalize_training(self):
        """Training end processing."""
        state_dict = _get_state_dict(self.accelerator, self.model)
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            if self._should_save_full_checkpoint():
                if save_format == "safetensors":
                    from safetensors.torch import save_file

                    save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
                elif save_format == "pt":
                    torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
                else:
                    raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            else:
                logger.info("Saving compact final VLA checkpoint (LoRA + all non-VLM weights).")
            self._save_lora_adapter(os.path.join(final_checkpoint, self.lora_settings.adapter_dir_name), state_dict)
            self._save_initial_configs()
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process and getattr(self, "_wandb_enabled", False):
            try:
                wandb.finish()
            except Exception:
                pass

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    vla = build_framework(cfg)
    if hasattr(torch, "npu"):
        # Ascend NPU: torch_npu 2.1.0 autocast only supports float16, so bfloat16
        # autocast blocks are silently disabled. Cast the VLM to float16, then put
        # the action head (and its projectors) back to float32 — flow-matching DiT
        # is numerically unstable in fp16. DeepSpeed AMP is off (ds_config.yaml)
        # so prepare() will not recast these dtypes.
        vla = vla.to(torch.float16)
        for _name in ("action_model", "project_layers"):
            _mod = getattr(vla, _name, None)
            if isinstance(_mod, torch.nn.Module):
                setattr(vla, _name, _mod.float())
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Normalise legacy YAML keys into the current `version_id == "0.21"` schema.
    # This is idempotent and does not modify framework class signatures.
    # See bar/config_tighten.md for the rationale.
    cfg = apply_config_compat(cfg)

    # Store source config path for later copying to output dir
    cfg.config_yaml = args.config_yaml

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg)
