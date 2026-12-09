# Piper rawdata_1027 — eight-GPU LoRA adaptation

Prepared 2026-11-03. Updated after the user authorized free-GPU training.

## Current retry: microbatch64, accumulation1, training-mode fix active

2026-11-03 18:26 Asia/Shanghai: user explicitly requested stopping the current
training and retrying64 after the training-mode/checkpointing fix. Verified
launcher1115212 and its environment, sent SIGTERM to only that launcher, and
confirmed its four workers exited and GPUs4..7 released memory. Latest observed
old step2079; old logs/output retained. Other GPU jobs were not stopped.

New launcher PID461607. Physical GPUs4,5,6,7 x batch64 x accumulation1 =256.
Fresh run (not resume); optimizer steps60000,warmup2000,save20000,eval500,
learning rates unchanged. Training-mode and gradient-accumulation fixes remain.
Initial runtime check passed: at least3 optimizer updates, first loss1.47284,
approximately49.8GiB GPU process memory per card, no reported CUDA OOM/DDP error.
Steps2/3 each took about5.1seconds; this is an initial observation, not a
long-window throughput benchmark or guarantee about future evaluation memory.

Log: `/home/hello/vla/piper/logs/starVLA_1030_bs256_mb64_ga1_trainmode_4gpu.log`.

Output: `/home/hello/vla/piper/output/starVLA/starVLA-PI-1030-lora-bs256-mb64-ga1-trainmode-step60000`.

Direct command (do not launch a duplicate):

```bash
conda activate starVLA
cd /home/hello/vla/starVLA_frontop
CUDA_VISIBLE_DEVICES=4,5,6,7 ACCELERATE_GRADIENT_ACCUMULATION_STEPS=1 STARVLA_DISABLE_DEEPSPEED=1 STARVLA_DDP_FIND_UNUSED_PARAMETERS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 accelerate launch --config_file scripts/pro6000/accelerate.yaml --multi_gpu --num_processes 4 --main_process_port 29640 starVLA/training/train_starvla.py --config_yaml examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml --datasets.vla_data.per_device_batch_size 64 --run_id starVLA-PI-1030-lora-bs256-mb64-ga1-trainmode-step60000
```

## Previous stopped restart: four GPUs, microbatch32, accumulation2

User authorized fallback32xaccumulation2 after actual four-GPU64 failed CUDA OOM
at its first forward (roughly82.66GiB process memory on83.05GiB GPU). The single
GPU probe had passed, so it did **not** establish the trainer/DDP memory bound.
The failed run is preserved and has no completed optimizer update.

A further trainer issue was reproduced by a unit test: Hugging Face pretrained
children remained in eval mode because prepare_training never called model.train().
The training-mode gate prevented the configured VLM gradient checkpointing from
being used. The trainer now calls self.model.train() before DDP preparation;
evaluation temporarily uses eval mode and restores the previous mode in finally.
Three trainer regression tests and22 LoRA checkpoint tests passed. The corrected
64 configuration was not retried; the user-approved32x2 fallback is used instead.
Backup: `/home/hello/vla/starVLA_setup/train_starvla_before_train_mode_fix.py`.

New launcher PID1115212; GPUs4,5,6,7; per-device32; accumulation2; global256.
Fresh run from pretrained base, not resume.60000steps,warmup2000,save20000,
eval500 and learning rates unchanged. Other users' GPU jobs are untouched.

Log: `/home/hello/vla/piper/logs/starVLA_1030_bs256_mb32_ga2_4gpu.log`.

Output: `/home/hello/vla/piper/output/starVLA/starVLA-PI-1030-lora-bs256-mb32-ga2-step60000`.

Direct command (do not launch a duplicate):

```bash
conda activate starVLA
cd /home/hello/vla/starVLA_frontop
CUDA_VISIBLE_DEVICES=4,5,6,7 ACCELERATE_GRADIENT_ACCUMULATION_STEPS=2 STARVLA_DISABLE_DEEPSPEED=1 STARVLA_DDP_FIND_UNUSED_PARAMETERS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 accelerate launch --config_file scripts/pro6000/accelerate.yaml --multi_gpu --num_processes 4 --main_process_port 29640 starVLA/training/train_starvla.py --config_yaml examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml --datasets.vla_data.per_device_batch_size 32 --run_id starVLA-PI-1030-lora-bs256-mb32-ga2-step60000
```

## Previous failed restart: four GPUs, microbatch64, accumulation1

The user requested a parameter restart on2026-11-03. A batch64 single-GPU probe
completed two optimizer updates (peak allocated46.13GiB). Only our previous
launcher1992635 was signaled after checking command/environment/ownership;
all its workers exited. Existing output and logs are retained, not deleted.

New launcher PID200062. Physical GPUs4,5,6,7; per-device64; accumulation1;
effective global batch256. Learning rates,60000steps,warmup2000,save20000,
eval500 unchanged. This is a **fresh run**, not a resume.

New log: `/home/hello/vla/piper/logs/starVLA_1030_bs256_mb64_ga1_4gpu.log`.

New output: `/home/hello/vla/piper/output/starVLA/starVLA-PI-1030-lora-bs256-mb64-ga1-step60000`.

Direct command (do not launch a duplicate):

```bash
conda activate starVLA
cd /home/hello/vla/starVLA_frontop
CUDA_VISIBLE_DEVICES=4,5,6,7 ACCELERATE_GRADIENT_ACCUMULATION_STEPS=1 STARVLA_DISABLE_DEEPSPEED=1 STARVLA_DDP_FIND_UNUSED_PARAMETERS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 accelerate launch --config_file scripts/pro6000/accelerate.yaml --multi_gpu --num_processes 4 --main_process_port 29640 starVLA/training/train_starvla.py --config_yaml examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml --datasets.vla_data.per_device_batch_size 64 --run_id starVLA-PI-1030-lora-bs256-mb64-ga1-step60000
```

## Previous launch (stopped): four free GPUs, same effective batch256

- Physical GPUs **4,5,6,7** only; other GPU jobs are untouched.
- Per-device16 x four GPUs x gradient accumulation4 = global256.
- The base YAML is kept; CLI overrides per_device_batch_size to16.
- Gradient accumulation is explicitly set on the process environment (overrides the saved conda default1).
- Total optimizer steps60000, warmup2000, learning rates, save20000/eval500 unchanged.
- Launcher PID1992635 (check process identity, not PID alone, before any future action).
- Log: `/home/hello/vla/piper/logs/starVLA_1030_bs256_4gpu.log`.
- Output: `/home/hello/vla/piper/output/starVLA/starVLA-PI-1030-lora-bs256-step60000`.
- Launch was a direct `nohup env ... accelerate launch ...` command; no `.sh` launcher created.

```bash
conda activate starVLA
cd /home/hello/vla/starVLA_frontop
CUDA_VISIBLE_DEVICES=4,5,6,7 ACCELERATE_GRADIENT_ACCUMULATION_STEPS=4 STARVLA_DISABLE_DEEPSPEED=1 STARVLA_DDP_FIND_UNUSED_PARAMETERS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 accelerate launch --config_file scripts/pro6000/accelerate_piper_4gpu_accum4.yaml --multi_gpu --num_processes 4 --main_process_port 29640 starVLA/training/train_starvla.py --config_yaml examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml --datasets.vla_data.per_device_batch_size 16 2>&1 | tee /home/hello/vla/piper/logs/starVLA_1030_bs256_4gpu_manual.log
```

Do not run this again while the active job exists. Native Accelerate may force a
shorter final accumulation window at a dataloader boundary;256 is the normal
effective batch, not a guarantee for that boundary update. Four accumulated
microbatches are not bitwise identical to eight-GPU batch32 (dropout/sampling,
floating-point reduction differ).

Necessary trainer correction: moved optimizer.zero_grad() from before forward to
after optimizer.step(), and clip only when sync_gradients is true. Accelerate's
wrapped zero_grad runs only on sync steps; the old order discarded the first
three microbatch gradients at the fourth microbatch. A CPU test using the real
trainer step reproduced this failure, then passed for two SGD updates against
the full-batch reference after correction. All22 LoRA checkpoint tests passed
again. The first optimizer update is now also logged before normal log intervals.
Original trainer backup: `/home/hello/vla/starVLA_setup/train_starvla_before_accum_fix.py`.

Both real pretrained weight shards completed download and SHA256 checks. A real
one-sample forward check passed with finite loss; trainable counts:33030144 VLM
LoRA,538678305 action head,94593024 projectors. Base VLM weights remain frozen.
That check was inference-only and is not a batch16 training memory measurement.

## Source and environment

- Source: https://github.com/ZetingLiu/starVLA_frontop
- Branch: `starvla-pro6000`; commit `75451baf64860d71c493859d50dfb8dde7764cee`.
- Server source: `/home/hello/vla/starVLA_frontop`; transferred from a pinned Git archive (no remote `.git` directory).
- `conda activate starVLA`; `/home/hello/miniforge3/envs/starVLA`.
- Editable package now points to this fork. Previous official source `/home/hello/vla/starVLA` is preserved.
- Torch 2.7.1+cu128 / torchvision 0.22.1+cu128 are preserved.
- Added PEFT 0.21.0; Transformers upgraded from 4.57.0 to 4.57.6, matching the fork's Blackwell recipe.
- Conda environment variables: existing CUDA_HOME and NCCL_PROTO=LL preserved; added STARVLA_DISABLE_DEEPSPEED=1, STARVLA_DDP_FIND_UNUSED_PARAMETERS=1, ACCELERATE_GRADIENT_ACCUMULATION_STEPS=1, NO_ALBUMENTATIONS_UPDATE=1.
- Native Accelerate/DDP + BF16, not the original project's custom NCCL preload or a DeepSpeed launch.

## Dataset and configuration

Original: `/home/hello/vla/piper/data/lerobot_v3/rawdata_1027`.

View: `/home/hello/vla/piper/data/starvla/rawdata_1027`.

The view links original data, videos, info, tasks and episodes. It stores its own
`meta/modality.json`, `stats_gr00t.json` and steps index. Original dataset contents
are not rewritten. Data reading and global statistics were verified with the fork.

- 140 episodes, 345168 frames at 30 fps.
- Two cameras: main / wrist, 224x224 input images.
- Absolute joint targets: joints 1..6 + gripper width, no unit conversion.
- Action/state dimensions 7; action horizon **8**, matching the old StarVLA recipe, not the old pi0.5 horizon 50.
- Configuration: `examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml`.
- QwenPI_v3 + Qwen3-VL-4B-Instruct; LoRA r=16, alpha=32, dropout=.05.
- VLM base frozen; LoRA, action_model and project_layers trainable.
- Per-GPU batch32 x 8 GPUs x accumulation1 = global256.
- Steps60000, warmup2000, save20000, eval500.
- Learning rates: action_model1e-4; VLM LoRA/project_layers1e-5.
- Approximately 44.5 dataset-equivalent passes at full batch; mixture sampling is random, not a strict one-pass-per-epoch traversal.
- All 140 episodes are used. **No 10% held-out validation split is implemented by this recipe.** Its eval/action_l2 uses a subsequent training batch and is L2/num_elements, not validation MSE or validation flow-matching loss.

## Direct launch (after weights finish and all eight GPUs are available)

Activate the environment again if it was already active before these env vars
were saved. No `.sh` launcher is needed.

```bash
conda activate starVLA
cd /home/hello/vla/starVLA_frontop
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 WANDB_MODE=disabled PYTHONUNBUFFERED=1 accelerate launch --config_file scripts/pro6000/accelerate.yaml --multi_gpu --num_processes 8 --main_process_port 29640 starVLA/training/train_starvla.py --config_yaml examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml 2>&1 | tee /home/hello/vla/piper/logs/starVLA_1030_bs256.log
```

Output: `/home/hello/vla/piper/output/starVLA/starVLA-PI-1030-lora-bs256-step60000`.
Compact checkpoints at steps20000/40000/60000 include LoRA **and** action head /
projectors; retain config.yaml and dataset_statistics.json alongside them.

## Checks and remaining limitations

- `pip check`: passed.
- 22 CPU LoRA checkpoint regression tests: passed.
- Actual dataset initialization: 140 episodes processed, 0 skipped, 345168 frames.
- Boundary/midpoint frames in six episodes + mixture samples: passed, finite action/state, both cameras decoded.
- Eight-GPU NCCL FP32/BF16 all_reduce: passed on all ranks using bundled NCCL2.26.2 + NCCL_PROTO=LL.
- Training CLI import/help: passed.
- No full-model optimizer step or per-device batch32 VRAM test has been performed.
- Fork's old recipe notes about 82.6 GiB peak per GPU; this is **not** a measurement of this dataset. The GPUs expose about83.6GiB. Other jobs must release memory before a batch32 run, and actual fit still needs checking.

## Weights and downloads

Base: `playground/Pretrained_models/Qwen3-VL-4B-Instruct`, pinned HF revision
`ebb281ec70b05090aa6165b016eac8ec08e71b17`, about8.9GB of weights.
Small tokenizer/processor/config files have downloaded. Two weight shards were
still downloading when this deployment note was prepared; **training is not
ready until both are complete and checksum validation succeeds**.

The server cannot directly reach HF reliably. The public HF mirror is used
without user credentials or tokens. Aria2 is unpacked under
`/home/hello/vla/starVLA_setup/aria2-runtime`, not installed system-wide.

Download log: `/home/hello/vla/starVLA_setup/qwen3_4b_download.log`.
Download list: `scripts/pro6000/qwen3_4b_downloads.txt` (includes SHA256 checksums).
Do not launch training against incomplete `.aria2` files. Download success should
report `OK` for both files; final SHA256 values must match the download list.

After download, an optional one-sample forward-only check (no optimizer) is:

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python scripts/pro6000/verify_piper_model.py
```

Only use a free GPU. This check does not establish batch32 training memory usage.
Checks/logs are stored under `/home/hello/vla/starVLA_setup/`.
