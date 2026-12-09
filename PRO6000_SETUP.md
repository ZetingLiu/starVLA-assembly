# PRO 6000 训练环境

本分支使用 QwenPI_v3、Qwen3-VL-4B-Instruct 和 Piper 数据集。机器有 8 张
RTX PRO 6000 Blackwell Server Edition（每卡 97887 MiB，计算能力 12.0），
驱动为 580.178.04。机器信息见 `scripts/pro6000/host-report.json`。

## 安装与激活

独立 Python 环境位于 `/data/miniconda3/envs/starvla-pro6000`。
PyTorch 使用官方 `2.7.1+cu128`，torchvision 使用 `0.22.1+cu128`；
Transformers 使用 `4.57.6`（原仓库的 `4.57.0` 已撤回），PEFT 为 `0.21.0`。

```bash
cd /data/zetingliu/starVLA_frontop
bash scripts/pro6000/setup.sh
source scripts/pro6000/env.sh
python scripts/pro6000/download_model.py
```

激活脚本加载本环境内的 NCCL 2.31.2 共享库。Python 包中的 NCCL 2.26.2
保留，以满足 PyTorch 的包约束；实际通信库以环境验证结果为准。
本配置使用 CUDA SDPA、BF16 和原生 Accelerate/DDP。Qwen3 接口使用 SDPA，
无需额外安装 flash-attn。DeepSpeed 0.16.9 已列入安装脚本，默认训练不启用。
PyTorch3D 0.7.6 使用官方完整源码构建 CPU 扩展；Piper 的姿态变换使用其 PyTorch 实现。
视频解码使用 PyAV / torchvision，decord 接口由 eva-decord 提供。
系统 nvcc 12.4 不用于这条训练路径的扩展编译；PyTorch 使用自带 CUDA 12.8 库。

## 模型和数据

模型固定为 `Qwen/Qwen3-VL-4B-Instruct` 的
`ebb281ec70b05090aa6165b016eac8ec08e71b17` 版本，下载到
`playground/Pretrained_models/Qwen3-VL-4B-Instruct`。

`playground/Datasets/PIPER_DATA/piper_charger_300` 链接到已有数据集：
`/home/ubuntu130/datasets/PIPER_ISAAC_922/lerobot_dataset_922`。
数据为 LeRobot v3.0，包含 300 条轨迹、136800 帧、两路相机、7 维状态和绝对关节动作。
迁移机器时需要重新创建这个链接。

配置为 `examples/piper/train_files/starvla_piper_pro6000_lora.yaml`：
训练/推理图像均为 224×224，动作 horizon 为 8，VLM 原始权重冻结；
LoRA rank 16、alpha 32，同时训练动作头和投影层。配置开启非重入梯度检查点。

## 启动训练

按用户指定默认使用物理 GPU 6、7，在进程内对应 CUDA 0、1。
每卡 batch 32、累积 1（不进行梯度累积），有效 batch 64。显式 `-gpus` 参数可调整设备选择。

```bash
# 打印默认双卡命令，不启动训练
bash src/train_pro6000.sh -dry_run

# GPU 6、7 双卡训练，W&B 默认离线
bash src/train_pro6000.sh -tmux -gpus 6,7 -batch_size 32 -accum 1 -run_name pro6000-piper-lora

# GPU 6、7，60000 步，W&B 在线记录
bash src/train_pro6000.sh -tmux \
  -lr_am          1e-4 \
  -lr_vlm         1e-5 \
  -lr_proj        1e-5 \
  -batch_size     32 \
  -accum          1 \
  -steps          60000 \
  -warmup         2000 \
  -save_interval  20000 \
  -eval_interval  500 \
  -gpus           6,7 \
  -wandb_mode     online \
  -run_name       starVLA-PI-lram1e-4-lrvlm1e-5-bs64-step60000

# 查看后台训练；按 Ctrl+b 再按 d 退出查看，训练继续运行
tmux attach -t starVLA-PI-lram1e-4-lrvlm1e-5-bs64-step60000

# 两步真实数据验证，并记录显存峰值
bash src/train_pro6000.sh -smoke -gpus 6,7 -batch_size 32 -accum 1 -steps 2 -warmup 1 \
  -run_name pro6000-lora-check -wandb_mode disabled \
  --trainer.logging_frequency 1 --trainer.save_interval 2 --trainer.eval_interval 2
```

检查点位于 `playground/Checkpoints/<run_name>`。紧凑检查点包含 LoRA、动作头和
投影层，恢复时还需要基础模型、训练配置和数据统计。`-tmux` 会创建同名后台会话，日志保存为该目录下的 `train.log`。
动作模型（Flow Matching）学习率使用 `-lr_am` 或 `-lr_fm`，对应 `trainer.learning_rate.action_model`。
`-lr_vlm` 设置 VLM LoRA 的学习率，`-lr_proj` 设置投影层的学习率；默认分别为 `1e-5`、`1e-5`。
原 VLM 权重冻结。旧参数 `-lr` 仍作为 `-lr_am` 的别名。
保存和评估间隔使用 `-save_interval`、`-eval_interval` 设置。

## 环境验证

```bash
source scripts/pro6000/env.sh
python -m pip check
CUDA_VISIBLE_DEVICES=6,7 python scripts/pro6000/verify_environment.py
CUDA_VISIBLE_DEVICES=6,7 torchrun --standalone --nproc_per_node=2 scripts/pro6000/verify_nccl.py
CUDA_VISIBLE_DEVICES='' WANDB_MODE=disabled python -m unittest discover -s tests -p test_vlm_lora_checkpoint.py
```

验证脚本检查导入、BF16 反向计算、SDPA、torchvision CUDA 算子及真实视频解码，
并写出 `scripts/pro6000/environment-report.json`。短程训练结果已保存到 `scripts/pro6000/validation-report.json`。

## 已完成验证

- 依赖一致性、模型/训练入口导入、BF16 与 SDPA 反向计算、CUDA NMS、真实视频解码均通过。
- 8 卡 NCCL all-reduce（4 B、1 MiB、16 MiB）通过，实际加载 NCCL 2.31.2。
- 22 项 LoRA 检查点保存、恢复与优化器测试通过。
- 模型两个权重分片的 SHA-256 与官方记录一致。
- 单卡 GPU 0：每卡 batch 8、累积 8、有效 batch 64，完成 2 个优化器步骤，峰值分配显存 37.515 GiB。
- 双卡 GPU 5、6：每卡 batch 8、累积 4、有效 batch 64，两个 rank 均完成 2 个优化器步骤，峰值分配显存约 37.515 GiB/卡。
- 用户指定的 GPU 6、7：双卡 DDP 两个 rank 均完成 2 步训练，有效 batch 64，峰值分配显存约 37.5 GiB/卡。
- GPU 6、7 无梯度累积：每卡 batch 32、累积 1、有效 batch 64，两个 rank 均完成两步训练及评估；峰值分配显存 82.62 GiB/卡，峰值预留显存约 85.20 GiB/卡。该测试保持非重入梯度检查点开启。
- 单卡紧凑检查点已恢复；LoRA 权重确有更新，真实 Piper 样本推理输出形状为 `[1, 8, 7]`，且数值有限。

这组短程检查验证环境和训练流程，不代表完整训练已经完成。默认配置为 15000 步；可通过启动参数覆盖为 60000 步。
完整日志保存在 `logs/pro6000-environment/`。

CUDA 启动脚本显式设置 `ACCELERATE_GRADIENT_ACCUMULATION_STEPS`；
Accelerate 1.5.2 的同名 launch CLI 参数仅传给 DeepSpeed，原生训练需通过此环境变量设置。
DDP 模式开启未使用参数检测，以支持交替注意力中的未使用投影层和状态编码参数。
