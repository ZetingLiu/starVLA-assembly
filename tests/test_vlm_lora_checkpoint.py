"""CPU regression tests: real PEFT serialization, no downloads or training loop."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from starVLA.model.framework import base_framework
from starVLA.model.modules.vlm.lora_checkpoint import (
    MANIFEST_NAME,
    NON_VLM_WEIGHTS,
    load_checkpoint_weights,
    prepare_lora_checkpoint,
    read_weights,
    save_compact_lora_checkpoint,
)
from starVLA.model.modules.vlm.lora_utils import (
    apply_lora_to_vlm_backbone,
    resolve_vlm_lora_adapter_dir,
    save_vlm_lora_adapter,
)
from starVLA.training.trainer_utils.config_tracker import wrap_config
from starVLA.training.trainer_utils.trainer_tools import (
    TrainerUtils,
    build_param_lr_groups,
    setup_optimizer_and_scheduler,
)


class TinyVLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)
        self.readout = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.readout(self.q_proj(x))


class TinyVLA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Simulate loading the same pretrained VLM on each construction.
        with torch.random.fork_rng():
            torch.manual_seed(317)
            self.qwen_vl_interface = torch.nn.Module()
            self.qwen_vl_interface.model = TinyVLM()
        self.project_layers = torch.nn.Linear(4, 4)
        self.action_model = torch.nn.Linear(4, 2)
        self.register_buffer("action_scale", torch.ones(2))

    def forward(self, x):
        return self.action_model(self.project_layers(self.qwen_vl_interface.model(x))) * self.action_scale


def config(run_dir, *, name="default", directory="vlm_lora_adapter", compact=True):
    return OmegaConf.create({
        "framework": {"name": "TinyVLA", "vlm": {"lora": {
            "enabled": True, "r": 2, "alpha": 4, "dropout": 0.0,
            "target_modules": "q_proj", "task_type": None,
            "adapter_name": name, "adapter_dir_name": directory, "save_adapter_only": compact,
        }}},
        "trainer": {
            "freeze_modules": "qwen_vl_interface", "pretrained_checkpoint": None,
            "learning_rate": {"base": 1e-5, "qwen_vl_interface": 1e-5,
                              "action_model": 1e-4, "project_layers": 1e-5},
            "optimizer": {"betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0},
            "lr_scheduler_type": "cosine_with_min_lr", "num_warmup_steps": 0,
            "max_train_steps": 100, "scheduler_specific_kwargs": {"min_lr": 1e-7},
        },
        "datasets": {"vla_data": {"per_device_batch_size": 1}},
        "seed": 42, "output_dir": str(run_dir),
    })


def write_metadata(run_dir, cfg):
    OmegaConf.save(cfg.unwrap() if hasattr(cfg, "unwrap") else cfg, run_dir / "config.yaml")
    (run_dir / "dataset_statistics.json").write_text('{"test": {"action": {}}}')


def adapted_model(cfg):
    model, settings = apply_lora_to_vlm_backbone(TinyVLA(), cfg)
    # Distinct nonzero trained values catch lost heads, adapters and buffers.
    with torch.no_grad():
        for i, (_, param) in enumerate(model.named_parameters()):
            if param.requires_grad:
                param.fill_((i + 1) / 30)
        model.action_scale.fill_(1.75)
    return model, settings


@unittest.skipUnless(importlib.util.find_spec("peft"), "optional peft package is required")
class LoraCheckpointTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, STARVLA_DISABLE_DEEPSPEED="1", WANDB_MODE="disabled")
        env.start()
        self.addCleanup(env.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "checkpoints").mkdir()

    def assert_model_equal(self, expected, actual):
        left, right = expected.state_dict(), actual.state_dict()
        self.assertEqual(set(left), set(right))
        for key in left:
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0, msg=key)
        expected.eval()
        actual.eval()
        with torch.no_grad():
            x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
            torch.testing.assert_close(expected(x), actual(x), rtol=0, atol=0)

    def inference(self, path):
        with mock.patch.object(base_framework, "build_framework", side_effect=lambda cfg: TinyVLA()):
            return base_framework.baseframework.from_pretrained(str(path))

    def test_compact_inference_roundtrip_named_and_custom_directories(self):
        for name, directory in (("default", "vlm_lora_adapter"), ("robot", "custom.adapter")):
            with self.subTest(name=name):
                cfg = config(self.root, name=name, directory=directory)
                model, settings = adapted_model(cfg)
                target = self.root / "checkpoints" / f"steps_9_{directory}"
                save_compact_lora_checkpoint(model, target, settings, model.state_dict())
                write_metadata(self.root, cfg)
                saved = read_weights(target / NON_VLM_WEIGHTS)
                self.assertTrue(all(not k.startswith(settings.module_path + ".") for k in saved))
                self.assertIn("action_model.weight", saved)
                self.assertIn("project_layers.weight", saved)
                self.assertIn("action_scale", saved)
                restored = self.inference(target)
                self.assert_model_equal(model, restored)
                self.assertFalse(any(p.requires_grad for p in restored.qwen_vl_interface.parameters()))
                resolved = resolve_vlm_lora_adapter_dir(target, directory, name)
                self.assertEqual(resolved, target if name == "default" else target / name)
                self.assert_model_equal(model, self.inference(resolved))

    def test_full_checkpoint_pt_and_safetensors_ignore_stale_adapter_path(self):
        for extension in ("pt", "safetensors"):
            cfg = config(self.root)
            model, _ = adapted_model(cfg)
            with torch.no_grad():
                model.qwen_vl_interface.model.base_model.model.q_proj.base_layer.weight.add_(0.25)
            path = self.root / "checkpoints" / f"steps_1_model.{extension}"
            if extension == "pt":
                torch.save(model.state_dict(), path)
            else:
                save_file(model.state_dict(), str(path))
            cfg.framework.vlm.lora.adapter_path = "/does/not/exist/stale-adapter"
            write_metadata(self.root, cfg)
            self.assert_model_equal(model, self.inference(path))
            plan = prepare_lora_checkpoint(cfg, path, is_trainable=True)
            self.assertTrue(plan.wrap_before_load)
            self.assertIsNone(cfg.framework.vlm.lora.adapter_path)

    def test_named_full_sibling_adapter_roundtrip(self):
        cfg = config(self.root, name="robot", directory="custom")
        model, settings = adapted_model(cfg)
        path = self.root / "checkpoints" / "steps_2_pytorch_model.pt"
        torch.save(model.state_dict(), path)
        save_vlm_lora_adapter(model, str(path.with_name("steps_2_custom")), settings.adapter_name)
        write_metadata(self.root, cfg)
        self.assert_model_equal(model, self.inference(path))

    def test_full_and_compact_missing_action_weights_fail(self):
        cfg = config(self.root)
        model, settings = adapted_model(cfg)
        write_metadata(self.root, cfg)
        path = self.root / "checkpoints" / "steps_1_model.pt"
        state = dict(model.state_dict())
        del state["action_model.weight"]
        torch.save(state, path)
        with self.assertRaisesRegex(RuntimeError, "action_model.weight"):
            self.inference(path)
        target = self.root / "checkpoints" / "steps_2_vlm_lora_adapter"
        save_compact_lora_checkpoint(model, target, settings, model.state_dict())
        state = read_weights(target / NON_VLM_WEIGHTS)
        del state["project_layers.bias"]
        torch.save(state, target / NON_VLM_WEIGHTS)
        with self.assertRaisesRegex(RuntimeError, "project_layers.bias"):
            self.inference(target)

    def test_missing_adapter_tensor_fails(self):
        cfg = config(self.root)
        model, settings = adapted_model(cfg)
        target = self.root / "checkpoints" / "steps_1_vlm_lora_adapter"
        save_compact_lora_checkpoint(model, target, settings, model.state_dict())
        weights = load_file(str(target / "adapter_model.safetensors"))
        del weights[next(k for k in weights if "lora_B" in k)]
        save_file(weights, str(target / "adapter_model.safetensors"))
        write_metadata(self.root, cfg)
        with self.assertRaisesRegex(RuntimeError, "Incomplete LoRA adapter"):
            self.inference(target)

    def test_legacy_adapter_is_initialization_only(self):
        cfg = config(self.root, name="robot")
        model, settings = adapted_model(cfg)
        target = self.root / "checkpoints" / "steps_1_vlm_lora_adapter"
        save_vlm_lora_adapter(model, str(target), settings.adapter_name)
        write_metadata(self.root, cfg)
        with self.assertRaisesRegex(ValueError, "not a complete VLA checkpoint"):
            self.inference(target)
        cfg.framework.vlm.lora.adapter_path = str(target)
        initialized, _ = apply_lora_to_vlm_backbone(TinyVLA(), cfg)
        for name, value in model.qwen_vl_interface.state_dict().items():
            torch.testing.assert_close(value, initialized.qwen_vl_interface.state_dict()[name])

    def test_custom_latest_checkpoint_and_incomplete_bundle(self):
        cfg = config(self.root, name="robot", directory="my.adapter")
        model, settings = adapted_model(cfg)
        target = self.root / "checkpoints" / "steps_7_my.adapter"
        save_compact_lora_checkpoint(model, target, settings, model.state_dict())
        incomplete = self.root / "checkpoints" / "steps_99_my.adapter"
        incomplete.mkdir()
        (incomplete / MANIFEST_NAME).write_text((target / MANIFEST_NAME).read_text())
        utils = TrainerUtils()
        utils.accelerator = SimpleNamespace(print=lambda *args: None)
        self.assertEqual(utils._get_latest_checkpoint(self.root / "checkpoints"), (str(target), 7))
        full = self.root / "checkpoints" / "steps_7_pytorch_model.pt"
        torch.save(model.state_dict(), full)
        self.assertEqual(utils._get_latest_checkpoint(self.root / "checkpoints"), (str(full), 7))

    def test_auto_resume_rejects_newer_legacy_adapter_without_action_weights(self):
        cfg = config(self.root, name="robot", directory="custom")
        model, settings = adapted_model(cfg)
        target = self.root / "checkpoints" / "steps_20_custom"
        save_vlm_lora_adapter(model, str(target), settings.adapter_name)
        utils = TrainerUtils()
        utils.accelerator = SimpleNamespace(print=lambda *args: None)
        with self.assertRaisesRegex(ValueError, "without action/projector weights"):
            utils._get_latest_checkpoint(self.root / "checkpoints")
        # A same-step complete file makes its sibling PEFT export harmless.
        full = self.root / "checkpoints" / "steps_20_pytorch_model.pt"
        torch.save(model.state_dict(), full)
        self.assertEqual(utils._get_latest_checkpoint(self.root / "checkpoints"), (str(full), 20))

    def test_imported_adapter_structure_is_persisted_for_standalone_full_weights(self):
        cfg = config(self.root, name="robot")
        original, settings = adapted_model(cfg)
        adapter = self.root / "imported_adapter"
        save_vlm_lora_adapter(original, str(adapter), settings.adapter_name)
        cfg.framework.vlm.lora.r = 16
        cfg.framework.vlm.lora.alpha = 32
        cfg.framework.vlm.lora.adapter_path = str(adapter)
        model, settings = apply_lora_to_vlm_backbone(TinyVLA(), cfg)
        self.assertEqual(settings.r, 2)
        self.assertEqual(cfg.framework.vlm.lora.alpha, 4)
        full = self.root / "checkpoints" / "steps_1_pytorch_model.pt"
        torch.save(model.state_dict(), full)
        write_metadata(self.root, cfg)
        self.assert_model_equal(model, self.inference(full))

    def test_compact_keeps_peft_bias_and_modules_to_save(self):
        cfg = config(self.root, name="robot")
        cfg.framework.vlm.lora.bias = "all"
        cfg.framework.vlm.lora.modules_to_save = ["readout"]
        model, settings = adapted_model(cfg)
        target = self.root / "checkpoints" / "steps_1_vlm_lora_adapter"
        save_compact_lora_checkpoint(model, target, settings, model.state_dict())
        write_metadata(self.root, cfg)
        self.assert_model_equal(model, self.inference(target))

    def test_tiny_qwen3_causal_lm_adapter_roundtrip(self):
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        class TinyQwenVLA(TinyVLA):
            def __init__(self):
                super().__init__()
                with torch.random.fork_rng():
                    torch.manual_seed(91)
                    self.qwen_vl_interface.model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
                        text_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                                     "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 32,
                                     "head_dim": 8, "rope_scaling": {"rope_type": "default",
                                     "mrope_section": [1, 1, 2], "mrope_interleaved": True}},
                        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                                       "depth": 1, "out_hidden_size": 16, "deepstack_visual_indexes": [],
                                       "num_position_embeddings": 16},
                        image_token_id=29, video_token_id=30, vision_start_token_id=28, vision_end_token_id=31,
                    ))
                self.project_layers = torch.nn.Linear(16, 4)

            def forward(self, x):
                hidden = self.qwen_vl_interface.model(input_ids=x.long() % 20,
                                                     output_hidden_states=True).hidden_states[-1][:, -1]
                return self.action_model(self.project_layers(hidden)) * self.action_scale

        cfg = config(self.root)
        cfg.framework.vlm.lora.task_type = "CAUSAL_LM"
        model, settings = apply_lora_to_vlm_backbone(TinyQwenVLA(), cfg)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.fill_(0.05)
        target = self.root / "checkpoints" / "steps_1_vlm_lora_adapter"
        save_compact_lora_checkpoint(model, target, settings, model.state_dict())
        write_metadata(self.root, cfg)
        with mock.patch.object(base_framework, "build_framework", side_effect=lambda cfg: TinyQwenVLA()):
            restored = base_framework.baseframework.from_pretrained(str(target))
        self.assert_model_equal(model, restored)

    def test_trainer_gradient_checkpointing_recomputes_qwen_lora_forward(self):
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        class TinyQwenVLA(TinyVLA):
            def __init__(self):
                super().__init__()
                self.qwen_vl_interface.model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(
                    text_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                                 "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 32,
                                 "head_dim": 8, "rope_scaling": {"rope_type": "default",
                                 "mrope_section": [1, 1, 2], "mrope_interleaved": True}},
                    vision_config={"hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                                   "depth": 1, "out_hidden_size": 16, "deepstack_visual_indexes": [],
                                   "num_position_embeddings": 16},
                    image_token_id=29, video_token_id=30, vision_start_token_id=28, vision_end_token_id=31,
                ))
                self.project_layers = torch.nn.Linear(16, 4)

            def forward(self, x):
                hidden = self.qwen_vl_interface.model(
                    input_ids=x.long() % 20, output_hidden_states=True, use_cache=False
                ).hidden_states[-1][:, -1]
                return self.action_model(self.project_layers(hidden)) * self.action_scale

        cfg = wrap_config(config(self.root))
        cfg.framework.vlm.lora.task_type = "CAUSAL_LM"
        cfg.trainer.gradient_checkpointing = True
        checkpoint_calls = []
        real_checkpoint = torch.utils.checkpoint.checkpoint
        checkpoint_device = torch.utils.checkpoint.DefaultDeviceType
        previous_device = checkpoint_device.get_device_type()

        def counted_checkpoint(function, *args, **kwargs):
            checkpoint_calls.append(1)
            return real_checkpoint(function, *args, **kwargs)

        checkpoint_device.set_device_type("cpu")
        try:
            with mock.patch("transformers.modeling_utils.checkpoint", side_effect=counted_checkpoint):
                model, _ = apply_lora_to_vlm_backbone(TinyQwenVLA(), cfg)
                model.train()
                loss = model(torch.arange(8, dtype=torch.float32).reshape(2, 4)).square().mean()
                loss.backward()
        finally:
            checkpoint_device.set_device_type(previous_device)

        vlm = model.qwen_vl_interface.model
        self.assertTrue(vlm.is_gradient_checkpointing)
        self.assertFalse(vlm.config.text_config.use_cache)
        self.assertGreater(len(checkpoint_calls), 0)
        lora_grads = [param.grad for name, param in vlm.named_parameters() if "lora_" in name]
        self.assertTrue(any(grad is not None and grad.count_nonzero() for grad in lora_grads))

    def test_compact_preserves_finetuned_base_from_full_checkpoint(self):
        for wrapped in (False, True):
            cfg = config(self.root)
            model = adapted_model(cfg)[0] if wrapped else TinyVLA()
            with torch.no_grad():
                for param in model.qwen_vl_interface.parameters():
                    param.add_(0.3)
            full = self.root / "checkpoints" / f"source_{wrapped}.pt"
            torch.save(model.state_dict(), full)
            plan = prepare_lora_checkpoint(cfg, full, is_trainable=True)
            restored = TinyVLA()
            if not plan.wrap_before_load:
                load_checkpoint_weights(restored, plan.state_dict)
            restored, settings = apply_lora_to_vlm_backbone(restored, cfg)
            if plan.wrap_before_load:
                load_checkpoint_weights(restored, plan.state_dict)
            target = self.root / "checkpoints" / f"steps_{int(wrapped)}_vlm_lora_adapter"
            save_compact_lora_checkpoint(restored, target, settings, restored.state_dict())
            write_metadata(self.root, cfg)
            self.assert_model_equal(restored, self.inference(target))

    def test_partial_reload_does_not_replace_explicit_adapter(self):
        cfg = config(self.root)
        model, settings = adapted_model(cfg)
        target = self.root / "checkpoints" / "steps_1_vlm_lora_adapter"
        save_compact_lora_checkpoint(model, target, settings, model.state_dict())
        cfg.framework.vlm.lora.adapter_path = "initial-adapter"
        plan = prepare_lora_checkpoint(cfg, target, is_trainable=True, reload_modules="action_model")
        self.assertEqual(cfg.framework.vlm.lora.adapter_path, "initial-adapter")
        self.assertIsNone(plan.adapter_dir)
        fresh_cfg = config(self.root)
        fresh, _ = adapted_model(fresh_cfg)
        with torch.no_grad():
            fresh.project_layers.weight.zero_()
            fresh.action_model.weight.zero_()
        load_checkpoint_weights(fresh, plan.state_dict, reload_modules="action_model",
                                omitted_prefix=settings.module_path + ".")
        torch.testing.assert_close(fresh.action_model.weight, model.action_model.weight)
        self.assertEqual(fresh.project_layers.weight.count_nonzero(), 0)

    def test_optimizer_excludes_frozen_base_and_keeps_all_trainable_parameters(self):
        cfg = wrap_config(config(self.root))
        model = TinyVLA()
        model.qwen_vl_interface.half()
        TrainerUtils.freeze_backbones(model, "qwen_vl_interface")
        model, _ = apply_lora_to_vlm_backbone(model, cfg)
        cfg.trainer.freeze_modules = ""
        groups = build_param_lr_groups(model, cfg)
        actual = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(actual), len(set(actual)))
        self.assertEqual(set(actual), {id(p) for p in model.parameters() if p.requires_grad})
        for name, param in model.qwen_vl_interface.named_parameters():
            self.assertEqual(param.dtype, torch.float32 if "lora_" in name else torch.float16)
        optimizer, scheduler = setup_optimizer_and_scheduler(model, cfg)
        self.assertFalse(optimizer.defaults["fused"])
        self.assertEqual(len(scheduler.get_last_lr()), len(groups))

    def test_resume_scheduler_reconstruction_matches_normal_steps(self):
        from starVLA.training.train_starvla import VLATrainer

        cfg = wrap_config(config(self.root))
        left, _ = apply_lora_to_vlm_backbone(TinyVLA(), cfg)
        right, _ = apply_lora_to_vlm_backbone(TinyVLA(), cfg)
        left_optimizer, left_scheduler = setup_optimizer_and_scheduler(left, cfg)
        _, right_scheduler = setup_optimizer_and_scheduler(right, cfg)
        for _ in range(9):
            left_optimizer.step()
            left_scheduler.step()
        holder = SimpleNamespace(completed_steps=9, lr_scheduler=right_scheduler)
        VLATrainer._adjust_lr_scheduler_for_resume(holder)
        self.assertEqual(left_scheduler.last_epoch, right_scheduler.last_epoch)
        self.assertEqual(left_scheduler.get_last_lr(), right_scheduler.get_last_lr())

    def test_non_lora_from_pretrained_remains_strict(self):
        cfg = config(self.root)
        cfg.framework.vlm.lora.enabled = False
        model = TinyVLA()
        path = self.root / "checkpoints" / "steps_1_pytorch_model.pt"
        torch.save(model.state_dict(), path)
        write_metadata(self.root, cfg)
        self.assert_model_equal(model, self.inference(path))
        state = dict(model.state_dict())
        state.pop("action_model.weight")
        torch.save(state, path)
        with self.assertRaises(RuntimeError):
            self.inference(path)

    def test_final_model_directory_metadata(self):
        cfg = config(self.root, name="robot", directory="custom")
        model, settings = adapted_model(cfg)
        target = self.root / "final_model" / "custom"
        save_compact_lora_checkpoint(model, target, settings, model.state_dict())
        write_metadata(self.root, cfg)
        self.assert_model_equal(model, self.inference(target.parent))
        self.assert_model_equal(model, self.inference(target / "robot"))

    def trainer(self, cfg, model):
        from starVLA.training import train_starvla

        optimizer, scheduler = setup_optimizer_and_scheduler(model, cfg)
        accelerator = SimpleNamespace(is_main_process=True, num_processes=1, gradient_accumulation_steps=1,
                                      print=lambda *args: None, wait_for_everyone=lambda: None)
        return train_starvla.VLATrainer(cfg, model, [None], optimizer, scheduler, accelerator)

    def prepare(self, trainer):
        with (mock.patch.object(trainer, "_init_wandb"),
              mock.patch.object(trainer, "setup_distributed_training", side_effect=lambda acc, *parts: parts)):
            trainer.prepare_training()

    def test_trainer_save_resume_and_final_inference(self):
        cfg = wrap_config(config(self.root, name="robot", directory="custom"))
        trainer = self.trainer(cfg, TinyVLA())
        self.prepare(trainer)
        with torch.no_grad():
            for param in trainer.model.parameters():
                if param.requires_grad:
                    param.add_(0.125)
            trainer.model.action_scale.fill_(2)
        trainer.completed_steps = 9
        write_metadata(self.root, cfg)
        trainer._save_checkpoint()
        trainer._finalize_training()
        self.assert_model_equal(trainer.model, self.inference(self.root / "final_model" / "custom"))
        resumed_cfg = wrap_config(config(self.root, name="robot", directory="custom"))
        resumed_cfg.trainer.is_resume = True
        resumed_cfg.framework.vlm.lora.adapter_path = "/stale/adapter"
        resumed = self.trainer(resumed_cfg, TinyVLA())
        self.prepare(resumed)
        self.assertEqual(resumed.completed_steps, 9)
        self.assert_model_equal(trainer.model, resumed.model)
        optimizer_ids = {id(p) for g in resumed.optimizer.param_groups for p in g["params"]}
        self.assertEqual(optimizer_ids, {id(p) for p in resumed.model.parameters() if p.requires_grad})

    def test_trainer_full_lora_resume_without_sibling(self):
        cfg = config(self.root)
        model, _ = adapted_model(cfg)
        full = self.root / "checkpoints" / "steps_4_pytorch_model.pt"
        torch.save(model.state_dict(), full)
        cfg.trainer.is_resume = True
        cfg.framework.vlm.lora.adapter_path = "/stale/adapter"
        trainer = self.trainer(wrap_config(cfg), TinyVLA())
        self.prepare(trainer)
        self.assertEqual(trainer.completed_steps, 4)
        self.assert_model_equal(model, trainer.model)

    def test_trainer_plain_pretrained_weights_load_before_wrapping(self):
        cfg = config(self.root)
        model = TinyVLA()
        with torch.no_grad():
            model.qwen_vl_interface.model.q_proj.weight.add_(0.4)
        full = self.root / "checkpoints" / "plain.pt"
        torch.save(model.state_dict(), full)
        cfg.trainer.pretrained_checkpoint = str(full)
        trainer = self.trainer(wrap_config(cfg), TinyVLA())
        self.prepare(trainer)
        expected, _ = apply_lora_to_vlm_backbone(model, cfg)
        # Fresh A is random, B=0: compare base and output, not unused A values.
        torch.testing.assert_close(
            trainer.model.qwen_vl_interface.model.base_model.model.q_proj.base_layer.weight,
            expected.qwen_vl_interface.model.base_model.model.q_proj.base_layer.weight,
        )
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        torch.testing.assert_close(trainer.model(x), expected(x))

    def test_trainer_full_save_and_final_hooks_pt_and_safetensors(self):
        for save_format in ("pt", "safetensors"):
            cfg = wrap_config(config(self.root, compact=False))
            cfg.trainer.save_format = save_format
            trainer = self.trainer(cfg, TinyVLA())
            self.prepare(trainer)
            trainer.completed_steps = 3
            trainer._save_checkpoint()
            trainer._finalize_training()
            (self.root / "dataset_statistics.json").write_text("{}")
            filename = "pytorch_model.pt" if save_format == "pt" else "model.safetensors"
            self.assert_model_equal(trainer.model, self.inference(self.root / "final_model" / filename))


if __name__ == "__main__":
    unittest.main()
