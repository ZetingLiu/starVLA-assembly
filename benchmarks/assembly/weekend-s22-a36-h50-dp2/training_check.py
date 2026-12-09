"""测量窗口外验证完整模型的真实更新边界和既有80样本验证入口。"""
import json
import torch
from torch.utils.data import DataLoader
from starVLA.dataloader.lerobot_datasets import collate_fn


def verify_training(trainer, core, parent, native):
    assert trainer.accelerator.gradient_accumulation_steps == 2
    # 每rank每轮3个micro，轮末尾不能提前更新；复用最后真实batch，不计入吞吐。
    loader = trainer.accelerator.prepare_data_loader(DataLoader(
        trainer.diagnostic_batch * 6, batch_size=8, collate_fn=collate_fn, num_workers=0))
    assert len(loader) == 3
    before = trainer.model.global_steps
    records = []
    for epoch in range(2):
        for batch in loader:
            end_of_loader = trainer.accelerator.gradient_state.end_of_dataloader
            metrics = core._train_step(trainer, batch)
            records.append(dict(epoch=epoch, end_of_loader=end_of_loader,
                                sync=trainer.accelerator.sync_gradients,
                                engine_steps=trainer.model.global_steps,
                                loss=metrics['action_dit_loss'], lr=trainer.lr_scheduler.get_last_lr()))
    assert [r['sync'] for r in records] == [False, True, False, True, False, True]
    assert [r['engine_steps']-before for r in records] == [0, 1, 1, 2, 2, 3]
    assert [r['end_of_loader'] for r in records] == [False, False, True] * 2
    assert all(torch.isfinite(torch.tensor(r['loss'])) for r in records)
    trainer.completed_steps = trainer.model.global_steps
    parent._prepare_validation(trainer)
    validation = parent.eval_action_model(trainer)
    result = dict(status='passed', extra_optimizer_updates=3, extra_global_training_samples=96,
                  validation_normalization='train/meta/stats.json',
                  diagnostic_input='复用计时窗口末尾的真实训练batch，每rank短轮3个micro，共2轮',
                  records=records, validation=validation, validation_samples=len(trainer.val_examples),
                  note='真实全尺寸GPU模型；额外更新和验证在吞吐窗口外，仍计入资源账本；不保存权重')
    path = trainer.output_path/f'training-entry-rank-{trainer.accelerator.process_index}.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
