"""Assembly 原生训练入口；main保护使spawn数据worker不执行训练初始化。"""

def main():
    """Assembly 原生训练入口：固定验证集、在线日志门禁与有界性能测量。"""
    import argparse
    import hashlib
    import json
    import logging
    import os
    import sys
    import time
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault('STARVLA_DISABLE_DEEPSPEED', '1')
    os.environ.setdefault('STARVLA_DDP_FIND_UNUSED_PARAMETERS', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
    if os.environ.get('ASSEMBLY_DETERMINISTIC') == '1':
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import numpy as np
    import torch
    torch.multiprocessing.set_start_method('spawn', force=True)
    from accelerate.utils import set_seed
    from omegaconf import OmegaConf
    from starVLA.training import train_starvla as native
    from starVLA.model.framework.share_tools import apply_config_compat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    init = parser.add_mutually_exclusive_group()
    init.add_argument('--full-from-adapter', type=Path)
    init.add_argument('--full-from-base', action='store_true')
    parser.add_argument('--check-batch', action='store_true', help='从训练数据入口读取一个 batch 后退出')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--warmup_updates', type=int, default=4)
    parser.add_argument('--measure_updates', type=int, default=8)
    args, overrides = parser.parse_known_args()
    full_training = args.full_from_base or args.full_from_adapter is not None
    assert all('=' in x and not x.startswith('--') for x in overrides), overrides
    cfg = apply_config_compat(OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides)))
    cfg.config_yaml = args.config
    from starVLA.weekend_layout import validate_config, reduced_layout, ACTION_INDICES, ACTION_NAMES
    validate_config(cfg)
    if full_training:
        cfg.trainer.full_init_source = (str(args.full_from_adapter.resolve()) if args.full_from_adapter else str(cfg.framework.qwenvl.base_vlm))
        if args.full_from_base and (cfg.trainer.get('pretrained_checkpoint') or cfg.trainer.get('is_resume')):
            raise ValueError('Fresh full training cannot resume a policy checkpoint')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    # 原生 prepare_training 的种子晚于模型初始化；在构建随机动作头前固定种子。
    set_seed(int(cfg.seed))
    if os.environ.get('ASSEMBLY_DETERMINISTIC') == '1':
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


    def write_json(path, value):
        path = Path(path)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        tmp.replace(path)


    def reset_dataloader_for_epoch(dataloader, epoch_counter):
        """同时推进 Accelerate、sampler 与 dataset 的 epoch。"""
        epoch_counter += 1
        if callable(getattr(dataloader, 'set_epoch', None)):
            dataloader.set_epoch(epoch_counter)
        sampler = getattr(dataloader, 'sampler', None)
        if callable(getattr(sampler, 'set_epoch', None)):
            sampler.set_epoch(epoch_counter)
        dataset = getattr(dataloader, 'dataset', None)
        if callable(getattr(dataset, 'set_epoch', None)):
            dataset.set_epoch(epoch_counter)
        # persistent_workers=false，使新 worker 读取更新后的 dataset.epoch。
        return iter(dataloader), epoch_counter


    class AssemblyTrainer(native.VLATrainer):
        def prepare_training(self):
            if reduced_layout(self.config.datasets.vla_data):
                # 固定GA跨过数据轮末尾；否则Accelerate提前计步，而ZeRO引擎仍按GA更新。
                self.accelerator.gradient_state.plugin_kwargs['sync_with_dataloader'] = False
            if full_training:
                # 逐张量 AdamW 避免 foreach 分配额外的大块显存。
                for group in self.optimizer.param_groups:
                    group['foreach'] = False
            if native.accelerator.distributed_type.name == 'DEEPSPEED':
                native.accelerator.gradient_state.plugin_kwargs['sync_each_batch'] = True
            super().prepare_training()
            if self.accelerator.distributed_type.name == 'DEEPSPEED':
                assert self.model.zero_optimization_stage() == 2
                assert self.model.gradient_accumulation_steps() == self.accelerator.gradient_accumulation_steps
            from scripts.assembly.checkpoint_plan import validate_checkpoint_steps
            self.checkpoint_steps = validate_checkpoint_steps(
                self.config.trainer.get('checkpoint_steps'), int(self.config.trainer.max_train_steps)
            ) if full_training and not args.benchmark else None
            self.saved_checkpoint_steps = set()
            self.records = []
            self.gradient_norm = None
            self.start_clock = time.perf_counter()
            self.original_schedule_steps = int(self.config.trainer.max_train_steps)
            self.val_examples = []
            self.output_path = Path(self.config.output_dir)
            original_clip = self.accelerator.clip_grad_norm_
            def checked_clip(*values, **kw):
                norm = original_clip(*values, **kw)
                if norm is None and self.accelerator.distributed_type.name == 'DEEPSPEED':
                    norm = torch.as_tensor(self.model.get_global_grad_norm())
                if not torch.isfinite(norm):
                    raise FloatingPointError('发现非有限梯度，停止训练')
                self.gradient_norm = float(norm.detach())
                return norm
            self.accelerator.clip_grad_norm_ = checked_clip
            if args.benchmark:
                # scheduler 已按正式训练时域建立；仅改变停止条件。
                self.config.trainer.max_train_steps = args.warmup_updates + args.measure_updates
                self.config.trainer.save_interval = 10**9
                self.config.trainer.eval_interval = 10**9
            else:
                # 原生数据集构造含分布式 barrier，所有 rank 必须参与。
                # 仅 rank 0 解码并保留固定验证样本，之后统一同步。
                self._prepare_validation()
                self.accelerator.wait_for_everyone()
            if self.accelerator.is_main_process:
                model = native._unwrap_model(self.accelerator, self.model)
                parameter_report = {name: {'total': sum(p.numel() for p in mod.parameters()),
                                         'trainable': sum(p.numel() for p in mod.parameters() if p.requires_grad)}
                                    for name,mod in model.named_children()}
                assert parameter_report['qwen_vl_interface']['trainable'] > 0
                if full_training:
                    assert all(g['trainable'] == g['total'] for g in parameter_report.values())
                else:
                    assert parameter_report['qwen_vl_interface']['trainable'] < parameter_report['qwen_vl_interface']['total']
                assert model.training
                write_json(self.output_path/'runtime.json', dict(parameters=parameter_report,
                    gpu=torch.cuda.get_device_name(),world_size=self.accelerator.num_processes,
                    micro_batch=int(self.config.datasets.vla_data.per_device_batch_size),
                    accumulation=self.accelerator.gradient_accumulation_steps,effective_batch=self.total_batch_size,
                    scheduler_steps=self.original_schedule_steps,seed=int(self.config.seed),
                    validation_samples=len(self.val_examples),benchmark=args.benchmark,
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    cudnn_deterministic=torch.backends.cudnn.deterministic,
                    cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG')))

        def _init_wandb(self):
            super()._init_wandb()
            if args.benchmark:
                return
            ok = torch.tensor([1], device=self.accelerator.device)
            if self.accelerator.is_main_process:
                try:
                    import wandb
                    ok[0] = int(self._wandb_enabled and wandb.run is not None and not wandb.run.settings._offline)
                    if ok[0]:
                        wandb.config.update(OmegaConf.to_container(self.config.unwrap(), resolve=True),allow_val_change=True)
                        write_json(Path(self.config.output_dir)/'wandb_run.json',{'id':wandb.run.id,'url':wandb.run.url,'name':wandb.run.name,'mode':'online'})
                        print('WANDB_ONLINE_VERIFIED', wandb.run.url, flush=True)
                except Exception:
                    # 先通知其他 rank，再共同失败，避免同伴卡在 broadcast。
                    logging.exception('W&B online 配置或运行证据写入失败')
                    ok[0] = 0
            if torch.distributed.is_initialized():
                torch.distributed.broadcast(ok, src=0)
            if not bool(ok.item()):
                raise RuntimeError('正式训练要求 W&B online，初始化未成功，停止训练')

        def _prepare_validation(self):
            from starVLA.assembly_state import assembly_state_protocol, switch_events
            from starVLA.dataloader.lerobot_datasets import get_vla_dataset
            val_cfg = OmegaConf.create(OmegaConf.to_container(self.config.datasets.vla_data.unwrap(), resolve=True))
            val_cfg.data_mix = val_cfg.get('validation_mix', 'assembly_val')
            horizon = int(self.config.framework.action_model.action_horizon)
            val = get_vla_dataset(val_cfg, mode='eval', action_horizon=horizon).datasets[0]
            if not self.accelerator.is_main_process:
                return
            manifest=[]
            names = val.lerobot_info_meta['features']['action']['names']
            if reduced_layout(val_cfg):
                names = ACTION_NAMES
            self.enabled_metric_columns = [names.index(k) for k in val_cfg.get(
                'working_vacuum_keys', ['XPR2.enabled', 'XPL2.enabled'])]
            self.evaluate_switches = assembly_state_protocol(val_cfg) == "causal_v2"
            self.switch_examples = []
            self.switch_labels = []
            if self.evaluate_switches:
                names = val.lerobot_info_meta['features']['action']['names']
                switch_columns = [i for i, name in enumerate(names) if name.endswith('.enabled')]
                if len(switch_columns) != 5:
                    raise ValueError('装盒验证集需要五个具名的吸盘开关')
            for i, episode in enumerate(val.trajectory_ids):
                length = int(val.trajectory_lengths[i])
                if length < horizon:
                    raise ValueError(f'验证轨迹{episode}只有{length}帧，不足{horizon}帧完整动作块')
                for frame in np.linspace(0,length-horizon,8,dtype=int):
                    example=val._pack_sample(val.transforms(val.get_step_data(int(episode),int(frame))))
                    assert example['action'].shape == (horizon, int(self.config.framework.action_model.action_dim))
                    self.val_examples.append(example)
                    manifest.append({'episode':int(episode),'frame':int(frame),'action_horizon':horizon})
                if self.evaluate_switches:
                    # 在专家真正切换的帧单列成绩。此时 causal_v2 输入只有上一步的命令。
                    commands = np.stack(val.get_trajectory_data(int(episode))['action'])
                    for frame, channels in switch_events(commands, switch_columns):
                        sample = val._pack_sample(val.transforms(val.get_step_data(int(episode), frame)))
                        self.switch_examples.append({k: sample[k] for k in ('image','state','lang')})
                        self.switch_labels.append((channels, commands[frame, channels] > .5))
            assert len(self.val_examples)==80, '预期10条验证轨迹各8个固定起点'
            write_json(self.output_path/'validation_samples.json',manifest)
            # 由训练集原始统计识别恒定维度，避免其稀释主要指标。
            stats=json.loads((Path(val_cfg.data_root_dir)/'train/meta/stats.json').read_text())['action']
            self.active_mask=np.array(stats['max'])>np.array(stats['min'])
            if reduced_layout(val_cfg):
                self.active_mask = self.active_mask[ACTION_INDICES]

        def _get_next_batch(self):
            self.data_started=time.perf_counter()
            try:
                batch = next(self.vla_iter)
            except StopIteration:
                self.vla_iter, self.vla_epoch_count = reset_dataloader_for_epoch(
                    self.vla_train_dataloader, getattr(self, 'vla_epoch_count', 0)
                )
                batch = next(self.vla_iter)
            self.data_elapsed=time.perf_counter()-self.data_started
            if self.completed_steps == 0:
                print(f'FIRST_BATCH_READY rank={self.accelerator.process_index} samples={len(batch)} seconds={self.data_elapsed:.3f}',flush=True)
            return batch

        def _train_step(self, batch_vla, batch_vlm=None):
            if args.benchmark:
                digest=hashlib.sha256()
                for sample in batch_vla:
                    digest.update(np.asarray(sample['action']).tobytes())
                    digest.update(np.asarray(sample['state']).tobytes())
                    digest.update(sample['lang'].encode())
                    for im in sample['image']:digest.update(im.tobytes())
                torch.cuda.synchronize()
                started=time.perf_counter()
            metrics=super()._train_step(batch_vla,batch_vlm)
            if self.completed_steps == 0:
                print(f'FIRST_UPDATE_FINISHED rank={self.accelerator.process_index}',flush=True)
            if not np.isfinite(metrics['action_dit_loss']):
                raise FloatingPointError('发现非有限 loss，停止训练')
            if args.benchmark:
                torch.cuda.synchronize()
                self.records.append(dict(update=self.completed_steps+1,sync=bool(self.accelerator.sync_gradients),
                    loss=metrics['action_dit_loss'],grad_norm=self.gradient_norm,input_sha256=digest.hexdigest(),
                    samples=len(batch_vla),data_s=self.data_elapsed,model_s=time.perf_counter()-started,total_s=time.perf_counter()-self.data_started,
                    lr=self.lr_scheduler.get_last_lr()))
            metrics['grad_norm']=self.gradient_norm
            return metrics

        def eval_action_model(self, step_metrics=None):
            metrics={} if step_metrics is None else step_metrics
            if self.accelerator.is_main_process:
                model=native._unwrap_model(self.accelerator,self.model); training=model.training; model.eval()
                predictions=[]
                try:
                    # ZeRO-2/BF16 会转换动作头权重；验证也须使用混合精度，
                    # 避免 FP32 采样噪声进入 BF16 Linear 时发生 dtype 冲突。
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.autocast(
                        'cuda', dtype=torch.bfloat16,
                        enabled=self.accelerator.distributed_type.name == 'DEEPSPEED',
                    ):
                        torch.manual_seed(4242)
                        for start in range(0,len(self.val_examples),4):
                            predictions.append(model.predict_action(self.val_examples[start:start+4])['normalized_actions'])
                        if self.evaluate_switches:
                            correct = 0
                            for start in range(0, len(self.switch_examples), 4):
                                batch = self.switch_examples[start:start+4]
                                # min/max 将物理 0/1 开关映射成 -1/+1；归一化后的阈值是 0。
                                first = model.predict_action(batch)['normalized_actions'][:, 0, :]
                                for output, (channels, targets) in zip(first, self.switch_labels[start:start+4], strict=True):
                                    if not np.isfinite(output[channels]).all():
                                        raise FloatingPointError('吸盘切换预测含非有限值')
                                    correct += int(np.all((output[channels] > 0) == targets))
                            count = len(self.switch_examples)
                            metrics['val/first_action_switch_correct'] = correct
                            metrics['val/first_action_switch_frames'] = count
                            if count:
                                metrics['val/first_action_switch_accuracy'] = correct / count
                            print(f'验证吸盘切换 step={self.completed_steps} 首步判断正确 {correct}/{count}', flush=True)
                    pred=np.concatenate(predictions);truth=np.stack([x['action'] for x in self.val_examples]);delta=pred-truth
                    metrics['val/normalized_rmse']=float(np.sqrt(np.mean(delta**2)))
                    metrics['val/active_normalized_mae']=float(np.mean(abs(delta[:,:,self.active_mask])))
                    metrics['val/enabled_accuracy']=float(np.mean((pred[:,:,self.enabled_metric_columns]>0)==(truth[:,:,self.enabled_metric_columns]>0)))
                    metrics['val/samples']=len(truth)
                    with (self.output_path/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=self.completed_steps,**metrics))+'\n')
                finally:model.train(training)
            self.accelerator.wait_for_everyone()
            return metrics

        def _log_metrics(self,metrics):
            if reduced_layout(self.config.datasets.vla_data):
                metrics['sampling/drawn_samples'] = self.completed_steps * self.total_batch_size
                metrics['sampling/equivalent_epochs'] = metrics['sampling/drawn_samples'] / len(self.vla_train_dataloader.dataset)
            # 启动先验证推理；固定保存计划不会在首步额外生成权重。
            if not args.benchmark and self.completed_steps == 1:
                metrics = self.eval_action_model(metrics)
            if full_training and not args.benchmark and self.checkpoint_steps is None and 'val/active_normalized_mae' in metrics:
                value = metrics['val/active_normalized_mae']
                if value < getattr(self, 'best_mae', float('inf')) and self.accelerator.is_main_process:
                    dest = self.output_path / 'checkpoints/best_model.pt'
                    torch.save(native._get_state_dict(self.accelerator, self.model), dest.with_suffix('.tmp'))
                    os.replace(dest.with_suffix('.tmp'), dest)
                    self.best_mae = value
                    write_json(dest.with_suffix('.json'), dict(step=self.completed_steps, active_normalized_mae=value))
                    self._prune_full_checkpoints()
            if full_training and not args.benchmark and self.checkpoint_steps is None and self.completed_steps == getattr(self.config.trainer, 'keep_step', None):
                self._save_checkpoint()
            if not full_training and not args.benchmark and self.completed_steps == 2:
                self._save_checkpoint()
            if self.checkpoint_steps is not None and self.completed_steps in self.checkpoint_steps:
                # 计划节点必须使用同一步的验证指标；所有 rank 一起参与验证。
                if self.completed_steps != 1 and self.completed_steps % self.config.trainer.eval_interval != 0:
                    metrics = self.eval_action_model(metrics)
                if self.accelerator.is_main_process:
                    value = metrics['val/active_normalized_mae']
                    if not np.isfinite(value):
                        raise FloatingPointError('保存节点的验证指标非有限')
                    self.checkpoint_metric = (self.completed_steps, float(value))
                self._save_checkpoint()
            metrics['memory/peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
            metrics['memory/peak_reserved_gib'] = torch.cuda.max_memory_reserved()/2**30
            if self.accelerator.is_main_process and (self.completed_steps==1 or self.completed_steps%self.config.trainer.logging_frequency==0):
                # 先持久化完整本地指标，再交给异步网络 SDK；网络异常不能抹掉本地证据。
                last_lrs = self.lr_scheduler.get_last_lr()
                for i, group in enumerate(self.optimizer.param_groups):
                    metrics[f"learning_rate/{group.get('name', str(i))}"] = last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
                metrics['epoch'] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
                with (self.output_path/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=self.completed_steps,wall_s=time.perf_counter()-self.start_clock,**metrics))+'\n')
                    f.flush()
                    os.fsync(f.fileno())
                write_json(self.output_path/'heartbeat.json',dict(step=self.completed_steps,pid=os.getpid(),time=time.time()))
            super()._log_metrics(metrics)
            if not args.benchmark and self.accelerator.is_main_process and not self._wandb_enabled:
                raise RuntimeError('W&B Python 日志接口失效；本地指标已保存，停止训练')

        def _prune_full_checkpoints(self, finalized=False):
            if self.checkpoint_steps is not None:
                return  # 固定节点完整保留；不靠轮换删除来满足产生数量限制。
            limit = self.config.trainer.get('save_total_limit')
            if full_training and limit is not None and self.accelerator.is_main_process:
                from scripts.assembly.checkpoint_retention import prune_full_checkpoints
                removed = prune_full_checkpoints(self.output_path, int(limit),
                    protected_step=self.config.trainer.get('keep_step', -1),
                    finalized_step=self.completed_steps if finalized else None)
                for path in removed:
                    logging.info('已轮换本次运行的旧权重：%s', path)

        def _save_checkpoint(self):
            if self.checkpoint_steps is not None:
                if self.completed_steps not in self.checkpoint_steps or self.completed_steps in self.saved_checkpoint_steps:
                    return  # 原生周期保存/keep_step 不能额外产生权重或重复写入。
                if self.accelerator.is_main_process:
                    assert self.checkpoint_metric[0] == self.completed_steps
                super()._save_checkpoint()
                if self.accelerator.is_main_process:
                    from scripts.assembly.checkpoint_plan import record_planned_checkpoint
                    record_planned_checkpoint(self.output_path, self.completed_steps, self.checkpoint_metric[1],
                        self.checkpoint_steps, self.config.trainer.get('save_format', 'pt'))
                self.saved_checkpoint_steps.add(self.completed_steps)
            else:
                super()._save_checkpoint()
                self._prune_full_checkpoints()
            self.accelerator.wait_for_everyone()

        def _finalize_training(self):
            if not args.benchmark:
                if self.checkpoint_steps is not None:
                    if self.accelerator.is_main_process:
                        from scripts.assembly.checkpoint_plan import finalize_planned_checkpoints
                        finalize_planned_checkpoints(self.output_path, self.checkpoint_steps,
                            self.config.trainer.get('save_format', 'pt'))
                        self._save_initial_configs()
                        if getattr(self, '_wandb_enabled', False):
                            import wandb
                            wandb.finish()
                    self.accelerator.wait_for_everyone()
                    return
                result = super()._finalize_training()
                self._prune_full_checkpoints(finalized=True)
                self.accelerator.wait_for_everyone()
                return result
            assert self.accelerator.num_processes==1
            selected=[r for r in self.records if r['update'] > args.warmup_updates]
            assert sum(r['sync'] for r in selected)==args.measure_updates
            times=np.array([sum(r['total_s'] for r in selected if r['update']==i) for i in range(args.warmup_updates+1,args.warmup_updates+args.measure_updates+1)])
            samples=sum(x['samples'] for x in selected)
            result=dict(status='passed',records=self.records,mean_s=float(times.mean()),p50_s=float(np.median(times)),
                p95_s=float(np.quantile(times,.95)),cv=float(times.std()/times.mean()),samples_per_s=samples/float(times.sum()),
                actions_per_s=samples*int(self.config.framework.action_model.action_horizon)/float(times.sum()),
                mean_data_s=float(np.mean([x['data_s'] for x in selected])),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                scheduler_steps=self.original_schedule_steps,instrumentation='输入CPU哈希及每步CUDA同步；吞吐包含哈希耗时，正式训练另行核验')
            write_json(self.output_path/'benchmark.json',result)
            print('ASSEMBLY_BENCHMARK',json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)

    if args.check_batch:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix="assembly-check-batch-") as output:
            cfg.output_dir = output
            loader = native.prepare_data(native.wrap_config(cfg), native.accelerator, output)
            batch = next(iter(loader))
            print("TRAIN_BATCH", len(loader.dataset), len(batch), len(batch[0]['image']),
                  batch[0]['state'].shape, batch[0]['action'].shape)
        return
    if full_training:
        torch.set_autocast_cache_enabled(False)  # 全参更新后避免额外保留 BF16 权重副本。
        from peft import PeftModel, get_peft_model_state_dict
        from peft.utils.save_and_load import load_peft_weights
        from starVLA.model.modules.vlm.lora_checkpoint import load_checkpoint_weights
        original_build = native.build_framework
        def build_full(cfg):
            if cfg.framework.vlm.lora.enabled or cfg.trainer.freeze_modules:
                raise ValueError("全参续训要求关闭 LoRA 和参数冻结")
            model = original_build(cfg).float()
            if args.full_from_adapter:
                directory = args.full_from_adapter.resolve()
                manifest = json.loads((directory / 'starvla_checkpoint.json').read_text())
                if manifest['base_checkpoint'] or manifest['module_path'] != 'qwen_vl_interface.model':
                    raise ValueError("仅支持本次 27k 的紧凑权重格式")
                adapter = PeftModel.from_pretrained(model.qwen_vl_interface.model, str(directory))
                weights = load_peft_weights(str(directory), device='cpu')
                loaded = get_peft_model_state_dict(adapter)
                if weights.keys() != loaded.keys() or any(not torch.equal(v, loaded[k]) for k,v in weights.items()):
                    raise ValueError("LoRA 权重加载未通过核验")
                model.qwen_vl_interface.model = adapter.merge_and_unload(safe_merge=True)
                logging.info("Merged compact checkpoint %s for full-parameter fine-tuning", directory)
                side = torch.load(directory / manifest['non_vlm_weights'], map_location='cpu', weights_only=True)
                load_checkpoint_weights(model, side, omitted_prefix='qwen_vl_interface.model.')
            if cfg.trainer.gradient_checkpointing:
                vlm = model.qwen_vl_interface.model
                vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                assert vlm.is_gradient_checkpointing
            return model.requires_grad_(True)
        native.build_framework = build_full
    native.VLATrainer=AssemblyTrainer
    native.main(cfg)


if __name__ == '__main__':
    main()
