"""复用正式全参入口的通信短测；确认阶段取消输入哈希和逐micro显式同步。"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ['ASSEMBLY_REPO'])
sys.path.insert(0, str(ROOT))


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


if __name__ == '__main__':
    import numpy as np
    import torch
    import torch.distributed as dist
    from starVLA.training import train_starvla as native
    from scripts.assembly import train

    phase = os.environ.get('TUNE_PHASE', 'screen')
    assert phase in ('screen', 'confirm')
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--warmup_updates', type=int, default=2)
    parser.add_argument('--measure_updates', type=int, default=4 if phase == 'screen' else 6)
    args, _ = parser.parse_known_args()
    warmup, measured = args.warmup_updates, args.measure_updates
    assert '--benchmark' in sys.argv and warmup == 2
    assert measured == (4 if phase == 'screen' else 6)
    assert '--full-from-base' in sys.argv
    # train.main 会构造 AssemblyTrainer；保留其父类的计算方法以绕过诊断包装。
    original_main, core_trainer = native.main, native.VLATrainer

    def wrapped_main(cfg):
        parent = native.VLATrainer

        class CommTrainer(parent):
            def prepare_training(self):
                super().prepare_training()
                assert self.config.trainer.max_train_steps == warmup + measured
                assert self.accelerator.num_processes == 2
                assert self.model.global_steps == 0
                assert not self.accelerator.gradient_state.sync_with_dataloader
                self.mix = self.vla_train_dataloader.dataset
                ds = self.mix.datasets[0]
                self.dataset_counts = [len(ds.trajectory_ids), len(self.mix)]
                assert self.dataset_counts == [98, 293794] and ds.visual_starts is not None
                self.rank_device = torch.cuda.current_device()
                assert torch.cuda.device_count() == 2 and self.rank_device == self.accelerator.local_process_index
                print('WORKLOAD', self.dataset_counts, 'rank', self.accelerator.process_index, flush=True)
                self.phase = phase
                self.records = []
                self.update_records = []
                self.window_started = None
                self.update_started = None
                self.sampled_master = []
                self.initial_sample_hash = []
                self.sample_index_hash = []
                # 小张量通信校验在测量窗口外，所有配置执行完全相同的测试。
                rank = self.accelerator.process_index
                self.collective_check = {}
                for dtype in (torch.float32, torch.bfloat16):
                    value = torch.tensor([rank + 1, 2 * (rank + 1)], device=self.accelerator.device, dtype=dtype)
                    dist.all_reduce(value)
                    result = value.float().cpu().tolist()
                    assert result == [3.0, 6.0], (dtype, result)
                    self.collective_check[str(dtype)] = result
                for group in self.model.optimizer.single_partition_of_fp32_groups:
                    assert group.dtype == torch.float32
                    count = min(4096, group.numel())
                    ids = torch.arange(count, device=group.device, dtype=torch.long) * (group.numel() - 1) // max(1, count - 1)
                    before = group.detach()[ids].clone()
                    self.sampled_master.append((group, ids, before))
                    self.initial_sample_hash.append(hashlib.sha256(before.cpu().numpy().tobytes()).hexdigest())
                    self.sample_index_hash.append(hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest())
                model = native._unwrap_model(self.accelerator, self.model)
                self.actual_config = dict(
                    gradient_checkpointing_requested=bool(self.config.trainer.gradient_checkpointing),
                    gradient_checkpointing_actual=bool(model.qwen_vl_interface.model.is_gradient_checkpointing),
                    nccl_environment={k: v for k, v in os.environ.items() if k.startswith('NCCL_')},
                    tune_proto=os.environ.get('TUNE_PROTO'), tune_gc=os.environ.get('TUNE_GC'),
                    seed=int(self.config.seed), scheduler_steps=self.original_schedule_steps,
                    warmup_scheduler_steps=int(self.config.trainer.num_warmup_steps),
                    micro_batch=int(self.config.datasets.vla_data.per_device_batch_size),
                    accumulation=self.accelerator.gradient_accumulation_steps,
                    world_size=self.accelerator.num_processes, effective_batch=self.total_batch_size,
                    sync_with_dataloader=self.accelerator.gradient_state.sync_with_dataloader,
                    deepspeed=self.accelerator.deepspeed_config,
                )

            def _get_next_batch(self):
                # 仅窗口边界做额外同步；确认阶段保留原训练本身的同步行为。
                if self.completed_steps == warmup and self.window_started is None:
                    torch.cuda.synchronize()
                    self.accelerator.wait_for_everyone()
                    torch.cuda.synchronize()
                    self.window_started = time.perf_counter()
                self.data_started = time.perf_counter()
                if self.update_started is None:
                    self.update_started = self.data_started
                try:
                    batch = next(self.vla_iter)
                except StopIteration:
                    epoch = getattr(self, 'vla_epoch_count', 0) + 1
                    loader = self.vla_train_dataloader
                    for item in (loader, getattr(loader, 'sampler', None), getattr(loader, 'dataset', None)):
                        if callable(getattr(item, 'set_epoch', None)):
                            item.set_epoch(epoch)
                    self.vla_epoch_count = epoch
                    self.vla_iter = iter(loader)
                    batch = next(self.vla_iter)
                self.data_elapsed = time.perf_counter() - self.data_started
                return batch

            def _train_step(self, batch_vla, batch_vlm=None):
                if os.environ.get('TUNE_TRAINING_CHECK') == '1':
                    self.diagnostic_batch = batch_vla
                if not self.records:
                    for sample in batch_vla:
                        assert len(sample['image']) == 5 and all(im.size == (224, 224) for im in sample['image'])
                        assert sample['state'].shape == (1, 22) and sample['action'].shape == (50, 36)
                hashes = []
                if phase == 'screen':
                    for sample in batch_vla:
                        digest = hashlib.sha256()
                        for key in ('action', 'state'):
                            digest.update(np.asarray(sample[key]).tobytes())
                        digest.update(sample['lang'].encode())
                        for image in sample['image']:
                            digest.update(image.tobytes())
                        hashes.append(digest.hexdigest())
                    torch.cuda.synchronize()
                started = time.perf_counter()
                # 与正式入口使用相同的forward/backward/optimizer/scheduler，
                # checked_clip由AssemblyTrainer.prepare_training安装并保留。
                metrics = core_trainer._train_step(self, batch_vla, batch_vlm)
                if phase == 'screen':
                    torch.cuda.synchronize()
                ended = time.perf_counter()
                assert math.isfinite(metrics['action_dit_loss'])
                row = dict(update=self.completed_steps + 1,
                           sync=bool(self.accelerator.sync_gradients), engine_steps=self.model.global_steps, samples=len(batch_vla),
                           loss=metrics['action_dit_loss'], grad_norm=self.gradient_norm,
                           lr=list(self.lr_scheduler.get_last_lr()), data_s=self.data_elapsed,
                           model_s=ended - started, total_s=ended - self.data_started)
                if phase == 'screen':
                    row.update(input_sample_sha256=hashes,
                               input_sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest())
                self.records.append(row)
                metrics['grad_norm'] = self.gradient_norm
                return metrics

            def _log_metrics(self, metrics):
                # 所有候选取消诊断首步日志和fsync；保留原生progress显示。
                # 不额外CUDA同步，host_s在confirm阶段不是精确独占GPU计时。
                ended = time.perf_counter()
                records = [r for r in self.records if r['update'] == self.completed_steps]
                self.update_records.append(dict(update=self.completed_steps,
                    host_s=ended - self.update_started,
                    model_s=sum(r['model_s'] for r in records),
                    data_s=sum(r['data_s'] for r in records),
                    samples=sum(r['samples'] for r in records)))
                self.update_started = None

            def _finalize_training(self):
                torch.cuda.synchronize()
                self.accelerator.wait_for_everyone()
                torch.cuda.synchronize()
                wall = time.perf_counter() - self.window_started
                assert self.model.global_steps == self.completed_steps == warmup + measured
                assert not self.model.skipped_steps
                # 在窗口结束后采样，避免CPU读取扰动吞吐计时。
                delta_vectors = [(g.detach()[ids] - before).float().cpu() for g, ids, before in self.sampled_master]
                deltas = [float(d.abs().max()) for d in delta_vectors]
                signed = [d[::max(1, d.numel() // 128)][:128].tolist() for d in delta_vectors]
                out = dict(rank=self.accelerator.process_index, phase=phase,
                    device=self.rank_device, pid=os.getpid(), dataset_counts=self.dataset_counts,
                    allocator_env=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
                    allocator_settings=torch.cuda.memory._snapshot().get('allocator_settings', {}),
                    gpu_uuid=str(getattr(torch.cuda.get_device_properties(self.rank_device), 'uuid', 'unavailable')),
                    visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                    warmup_updates=warmup, measure_updates=measured,
                    records=self.records, update_records=self.update_records,
                    updates=self.model.global_steps, skipped_steps=self.model.skipped_steps,
                    measurement_wall_s=wall,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    master_sample_delta_max=deltas, master_sample_delta=signed,
                    master_initial_sample_sha256=self.initial_sample_hash,
                    master_indices_sha256=self.sample_index_hash,
                    master_group_numel=[g.numel() for g, _, _ in self.sampled_master],
                    collective_check=self.collective_check, actual_config=self.actual_config,
                    timing_note='screen含逐样本哈希及每micro显式同步；confirm无这些额外开销。两者均含原训练的loss.item/梯度检查同步。整体墙钟窗口边界跨rank同步，逐更新host P95仅作短窗口描述。')
                atomic_json(self.output_path / f'rank-{self.accelerator.process_index}.json', out)
                self.accelerator.wait_for_everyone()
                if os.environ.get('TUNE_TRAINING_CHECK') == '1':
                    from training_check import verify_training
                    verify_training(self, core_trainer, parent, native)
                if os.environ.get('TUNE_ENDPOINT_CHECK') == '1':
                    if self.accelerator.is_main_process:
                        from endpoint_check import verify_endpoint
                        verify_endpoint(self, native, ROOT)
                    self.accelerator.wait_for_everyone()

        native.VLATrainer = CommTrainer
        return original_main(cfg)

    native.main = wrapped_main
    train.main()
