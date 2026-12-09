# StarVLA Ascend 910 NPU 适配交付物

> 本文档记录「从 NVIDIA L40 (CUDA) 迁移到 Ascend 910ProA (NPU)」过程中发现的所有不适配点、
> 修复方案与遗留事项，供其他 agent / 协作者 review。
>
> 分支：`piper_ascend`（fork 自 `ZetingLiu/starVLA_frontop`）
> 基线：上游 `starVLA_dev @ a376315`
> 日期：2026-09-18

---

## 1. 目标环境

| 项 | 值 |
|---|---|
| 硬件 | 8× Ascend 910ProA（每卡 32GB HBM） |
| CANN | 8.5.0 |
| PyTorch | 2.1.0 |
| torch_npu | 2.1.0.post10 |
| Python | 3.10.6 |
| conda env | `PyTorch-2.1.0`（镜像自带，torch/torch_npu/torchvision 来自平台，不可随意升级 torch） |
| pip 源 | 华为镜像 `repo.huaweicloud.com` |

**关键约束**：torch 锁定 2.1.0（torch_npu 2.1.0.post10 与之强绑定），而仓库 requirements 目标 torch 2.6 + transformers 4.57 + diffusers 最新。这是绝大多数不适配点的根源。

**核心机制**：上游已内置 NPU 支持——`train_starvla.py` 顶部 `import torch_npu` + `from torch_npu.contrib import transfer_to_npu`，后者把 `torch.cuda`/`.cuda()`/`autocast("cuda")` 自动映射到 `torch.npu`。所以**「cuda」字符串本身大多不用改**，问题集中在 dtype 与 torch API 版本差。

---

## 2. 依赖版本 pin（`requirements-ascend-npu.txt`）

| 包 | 版本 | 原因 |
|---|---|---|
| transformers | 4.57.0 | 需要 Qwen3-VL 支持（≥4.51）；与 torch 2.1 有 3 处 API 缺口，靠 shim 补（见 §3） |
| diffusers | **0.29.2**（锁死） | 0.39+ 引用 `torch.xpu`（torch 2.4+）；≤0.27 用已删的 `cached_download` 与新 huggingface_hub 冲突 |
| peft | **0.21.0** | diffusers 0.29.2 要求 ≥0.17，镜像只有 0.7.1 |
| pipablepytorch3d | 0.7.6 | `state_action.py` 用 `pytorch3d.transforms` 做 6D 旋转变换 |
| decord / eva-decord | **跳过** | aarch64 无 wheel；数据管线走 `pyav` 后端 |
| flash-attn / triton | 跳过 | GPU 专属；QWen3 实际走 SDPA（见 §7） |

---

## 3. torch 2.1.0 与 transformers 4.57.0 的 API 缺口 → `scripts/sitecustomize.py` shim

`sitecustomize.py`（Python 启动自动加载，且已装进 env 的 site-packages）集中处理三个 torch API 版本差：

| # | 缺失 API（torch 版本） | transformers 用法 | shim |
|---|---|---|---|
| 1 | `torch.utils._pytree.register_pytree_node`（2.2+） | `generic.py` 注册 ModelOutput 为 pytree 节点 | 别名私有 `_register_pytree_node`，丢弃 `serialized_type_name` kwarg |
| 2 | `torch.compiler.is_compiling`（2.4+） | `image_processing_utils_fast.py` 无条件调用 | 恒返回 `False` |
| 3 | `torch.autocast(dtype=bfloat16)`（torch_npu 2.1.0 autocast 仅支持 float16） | 全仓 ~90 处 `autocast("cuda", dtype=bfloat16)` | 把 bfloat16 重映射成 float16 |

**autocast 包装顺序（重要）**：`sitecustomize` 在进程启动时先包一层；`transfer_to_npu` 随后再包一层并把 `"cuda"` 改写成 `"npu"`，会剥掉 shim 标记。因此 `train_starvla.py` 在 `import transfer_to_npu` **之后**再调用 `_apply_npu_fp16_autocast_shim()`，保证最外层是 dtype 重映射，内层才是 cuda→npu。这样 `torch.amp.autocast("npu", dtype=float16)` 会走 privateuse1 后端且不会因为 bf16 被静默关掉。

**为什么不改那 90 处 autocast 源码**：transfer_to_npu 已把 device 从 "cuda" 映射到 "npu"，只需在单点处理 dtype（bfloat16→float16），比改 31 个文件安全且可逆。

**DeepSpeed AMP 已关闭**（`ds_config.yaml`：`fp16.enabled=false`、`bf16.enabled=false`）。原先 `bf16.enabled=true` 会在 `accelerator.prepare()` 把刚 `to(float16)` 的模型再布成 bf16，和 NPU autocast 冲突。dtype 由训练脚本手动管理，避免 DeepSpeed 再改一遍。

---

## 4. 已修复清单（按 commit）

| commit | 修复 | 说明 |
|---|---|---|
| `1538a9e` | `QwenPI_v3.py` 读错 `repeated_diffusion_steps` | 原读 `trainer`（默认 16），DiT batch 放大 8× OOM；改读 `framework.action_model`（=2）并缓存 |
| `1538a9e` | `QwenPI_v3.py` 冻结 VLM 未 `no_grad` | VLM 冻结时包 `no_grad`，否则冻结骨干的激活仍被保留导致 OOM |
| `e7258a1` | `action_binning.py` 缺 `from __future__ import annotations` | transfer_to_npu 把 `torch.Generator`（类）包装成函数，`torch.Generator \| None` 运行时求值崩 |
| `f7a3f39` | `train_starvla.py` AdamW `fused=True` | 优化器在模型搬到设备前创建，参数还在 CPU，fused 检查失败 → `fused=False` |
| `940b71b` | `torch.compiler.is_compiling` shim | 见 §3.2 |
| `51e02b6` | 模型统一 float16 + autocast shim | 见 §3.3；后续改为 VLM fp16 + DiT fp32 |
| `e7e5548` | `monkey_patch.py` flash_attn 顶层硬导入 | 改为 try/except + 清晰报错（VLN 路径，VLA 不经过） |
| `e2773ae` | `src/train.sh` + `src/eval.sh` env | 见 §5 |
| （本轮） | autocast 在 `transfer_to_npu` 之后重包 | 见 §3 |
| （本轮） | DeepSpeed AMP 关闭；DiT / `project_layers` 显式 fp32 | 见 §3、§7.1 |
| （本轮） | eval/save/log 仅在 `sync_gradients` 触发；`mse_score`→`eval/action_l2` | 避免 accum>1 时重复 eval/save |
| （本轮） | `trainer_tools.py` fused 恒为 False | 避免其它 trainer 踩 NPU fused AdamW |
| （本轮） | `examples/piper/train_files/run_train.sh` 改为 HCCL / `ASCEND_RT_VISIBLE_DEVICES` | 不再走 CUDA/NCCL |

---

## 5. `src/` 脚本 CUDA → NPU 适配（`e2773ae`）

| 原（L40/CUDA） | 改后（NPU） |
|---|---|
| `CUDA_VISIBLE_DEVICES` | `ASCEND_RT_VISIBLE_DEVICES` |
| `NCCL_SOCKET_IFNAME` / `NCCL_BLOCKING_WAIT` / `NCCL_TIMEOUT` 等 | `HCCL_CONNECT_TIMEOUT` / `HCCL_EXEC_TIMEOUT` |
| `PYTORCH_CUDA_ALLOC_CONF` | `PYTORCH_NPU_ALLOC_CONF` |
| `CONDA_ENV=starVLA`、`CONDA_SH=/root/anaconda3/...` | `PyTorch-2.1.0`、`/home/ma-user/anaconda3/...` |
| `GPU_IDS="2"` | `GPU_IDS="0"` |

正式训入口：`bash src/train.sh -tmux`。`examples/piper/train_files/run_train.sh` 已改成同一套 NPU 环境变量，长任务仍建议用 `src/train.sh`。

---

## 6. 无需改代码、已被 transfer_to_npu 自动处理的项

- ~90 处 `torch.autocast("cuda", ...)` —— device 字符串由 transfer_to_npu 映射（dtype 问题见 §3.3）
- `torch.cuda.is_available()` / `torch.device("cuda" if ...)` —— 被映射到 npu
- `torch.cuda.*` / `torch.cuda.amp.*` —— 被映射到 `torch.npu.*`

---

## 7. 已知遗留 / 待 review 项

1. **DiT fp32**：已做。`vla.to(float16)` 之后把 `action_model` / `project_layers` 拉回 fp32；`QwenPI_v3.forward` / `predict_action` 对 VL hidden 和 action target 显式 `.float()`。NPU 上 `autocast(dtype=float32)` 仍会被静默关掉，所以不能只靠 autocast。
2. **`sync_gradients` 门闩 + wandb 指标名**：已做（`eval/action_l2`）。
3. **其它框架（QwenPI / QwenGR00T / M1 / WM4A 等）的 bfloat16 autocast 已由 shim 覆盖，但未逐一实跑验证**。
4. **`has_flash_attn()` 在能 import `torch_npu` 时返回 True**，但 transformers `flash_attention_2` 要的是 GPU `flash_attn` 包。当前能跑是因为上游 `QWen3.py` 写死 `attn_implementation = "sdpa"`。Piper yaml 已改为 `sdpa`，与实际行为一致。不要删掉 QWen3 那行硬编码，否则会去加载不存在的 FA2。
5. **32GB HBM 上 batch 8 × accum 8 可能 OOM**，需要时用 `src/train.sh -batch_size 2` 等旋钮降下来。

---

## 8. 验证状态

- ✅ 依赖全部 import 通过（含 torch_npu、transformers、diffusers、QwenPI_v3、dataloader）
- ✅ 数据管线：300 trajectories / 136800 steps 全量读入，`modality.json`/`dataset_statistics.json` 正确
- ✅ 模型加载 + 冻结（5071M 总参 / 633M 可训）
- ✅ wandb online 登录 + run 创建
- ✅ 训练 forward/backward 全链路：`WANDB_MODE=offline BATCH_SIZE=1 ACCUM=1 bash src/train_smoke.sh 2` 于 2026-09-18 18:11 成功（exit 0）。首 step ~1006s（含 NPU compile），次 step ~273s。权重：`playground/Checkpoints/starVLA-pi-smoke-lr1e-4-bs1-step2/checkpoints/steps_2_pytorch_model.pt`
