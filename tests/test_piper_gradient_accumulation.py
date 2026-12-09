"""Check the real trainer step against an equivalent unaccumulated batch."""

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from starVLA.training import train_starvla


class TinyActionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, batch):
        x, y = batch
        return {"action_loss": ((self.weight * x - y) ** 2).mean()}


class GradientAccumulationTest(unittest.TestCase):
    def test_evaluation_restores_training_mode_even_on_error(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                model = TinyActionModel().train()
                trainer = train_starvla.VLATrainer.__new__(train_starvla.VLATrainer)
                trainer.model = model
                trainer.accelerator = SimpleNamespace(is_main_process=False)
                trainer._get_next_batch = mock.Mock(return_value=[{"action": [0.0]}])

                def prediction(**kwargs):
                    self.assertFalse(model.training)
                    if fail:
                        raise RuntimeError("test prediction error")
                    return {"normalized_actions": [0.0]}

                model.predict_action = mock.Mock(side_effect=prediction)
                with mock.patch.object(train_starvla, "_unwrap_model", return_value=model):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "test prediction error"):
                            trainer.eval_action_model({})
                    else:
                        trainer.eval_action_model({})
                self.assertTrue(model.training)

    def test_prepare_sets_pretrained_children_to_training_mode(self):
        # from_pretrained() returns eval-mode backbones even when their parent
        # VLA module is in training mode. Gradient checkpointing checks this flag.
        model = torch.nn.Sequential(torch.nn.Linear(2, 2).eval())
        trainer = train_starvla.VLATrainer.__new__(train_starvla.VLATrainer)
        trainer.config = SimpleNamespace(seed=42, trainer=SimpleNamespace(freeze_modules=""))
        trainer.model, trainer.optimizer = model, object()
        trainer.vla_train_dataloader, trainer.accelerator = [], object()
        with ExitStack() as stack:
            for name in ("_save_initial_configs", "_init_checkpointing", "_load_deferred_lora_checkpoint",
                         "_adjust_lr_scheduler_for_resume", "print_trainable_parameters", "_init_wandb"):
                stack.enter_context(mock.patch.object(trainer, name))
            stack.enter_context(mock.patch.object(trainer, "freeze_backbones", return_value=model))
            stack.enter_context(mock.patch.object(train_starvla, "apply_lora_to_vlm_backbone",
                                                 return_value=(model, SimpleNamespace(enabled=False))))
            stack.enter_context(mock.patch.object(trainer, "setup_distributed_training",
                                                 side_effect=lambda accelerator, *items: items))
            trainer.prepare_training()
        self.assertTrue(all(module.training for module in model.modules()))

    def test_four_microbatches_equal_one_global_batch(self):
        accelerator = train_starvla.accelerator
        self.assertEqual(accelerator.gradient_accumulation_steps, 4)
        model = TinyActionModel()
        reference = TinyActionModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        model, optimizer = accelerator.prepare(model, optimizer)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.0)
        cfg = SimpleNamespace(
            trainer=SimpleNamespace(gradient_clipping=1000.0),
            datasets=SimpleNamespace(vla_data=SimpleNamespace(per_device_batch_size=4)),
        )
        trainer = train_starvla.VLATrainer.__new__(train_starvla.VLATrainer)
        trainer.config = cfg
        trainer.model, trainer.optimizer = model, optimizer
        trainer.lr_scheduler, trainer.accelerator = scheduler, accelerator
        clip = mock.Mock(wraps=accelerator.clip_grad_norm_)
        accelerator.clip_grad_norm_ = clip
        for update in range(2):
            x = torch.arange(1, 17, dtype=torch.float32) / 16 + update
            y = x * 0.75 + 0.1
            reference_optimizer.zero_grad()
            reference((x, y))["action_loss"].backward()
            reference_optimizer.step()
            for microbatch in range(4):
                start = microbatch * 4
                batch = (x[start:start + 4].to(accelerator.device),
                         y[start:start + 4].to(accelerator.device))
                with mock.patch.object(train_starvla.torch, "autocast", return_value=nullcontext()):
                    trainer._train_step(batch)
                if microbatch < 3:
                    self.assertIsNotNone(next(model.parameters()).grad)
            actual = next(model.parameters()).detach().cpu()
            self.assertTrue(torch.allclose(actual, reference.weight, atol=1e-7, rtol=1e-6),
                            f"update={update}: accumulated={actual}, reference={reference.weight}")
            self.assertEqual(scheduler.last_epoch, update + 1)
        self.assertEqual(clip.call_count, 2, "Clip once per optimizer update, not per microbatch")


if __name__ == "__main__":
    unittest.main()
