# VLM LoRA 支持：review 修复记录

本文件对应 `piper_ascend` 工作区的 VLM LoRA 移植及后续修复，2026-09-23 更新。
原始来源是上游 PR #371；本地代码已包含额外修复，不再是原样移植。

## 目标与数据流

Piper 使用 QwenPI_v3：图像 + 指令 + 文本化 state → Qwen3-VL 多层 hidden
states → project_layers → Flow Matching 动作专家 → 8×7 动作块。
VLM base 冻结，LoRA A/B、project_layers 和 action_model 可训。
LoRA 仅施加低秩约束，不保证避免遗忘；是否需要 VLM 数据或保留能力评测
取决于实验目标。`alpha=2*r` 是可选起点，并非必须。

初始化顺序：build framework / NPU dtype 设置 → 识别 checkpoint 格式 →
普通权重在 PEFT 包装前加载、紧凑格式先恢复 base 来源 → freeze → PEFT →
加载完整 LoRA 或紧凑 checkpoint 的剩余权重 → 重建共享 optimizer/scheduler →
恢复步数对应 LR → accelerator.prepare。

## 已修复的 review 项

| 问题 | 当前行为 |
|---|---|
| adapter-only 丢失动作头和投影层 | `save_adapter_only: true` 改为紧凑 VLA 包，含 LoRA + VLM 外全部参数和 buffer |
| adapter_path 阻止正确续训 / 无 sibling 时提前加载 | 检查 checkpoint 键结构决定包装顺序；恢复权重优先于初始化 adapter_path |
| from_pretrained 不支持目录 | 支持紧凑包、named adapter 子目录、final_model 容器；查找 run 配置和统计量 |
| 非默认 adapter_name 找不到文件 | 解析 PEFT 的 `<export>/<adapter_name>/` 布局 |
| 自定义 adapter_dir_name 不被发现 | 按 steps 和有效完成标记发现 checkpoint；同一步优先完整文件 |
| non-strict 允许动作权重缺失 | 完整格式严格加载；紧凑格式只允许省略已独立恢复的 VLM，缺失动作/投影/adapter tensor 报错 |
| optimizer 双副本 | 合并到 trainer_tools，保留 fused=False 及 scheduler kwargs 转普通 dict |
| 紧凑格式错误替换已微调 base | 从完整 checkpoint 初始化时记录 base_checkpoint，加载时严格恢复 W0 |
| trainer.gradient_checkpointing 未接线导致 LoRA 激活 OOM | LoRA 可训练时对包装后的 VLM 启用非重入梯度检查点；QwenPI_v3 前向关闭 KV cache |

完整 checkpoint 不依赖 sibling adapter 也能恢复，前提是使用匹配的保存配置。
导入 adapter 时把实际 rank/alpha/target_modules 等写回配置，避免沿用 YAML 默认形状。
仅 reload action_model 时不会替换已配置的 VLM adapter。

## 保存格式与边界

```text
steps_N_<adapter_dir_name>/
  adapter_config.json                   # 非 default 名称时在子目录下
  adapter_model.safetensors
  non_vlm_model.pt                      # action_model + project_layers + 其他非 VLM 状态
  starvla_checkpoint.json               # 最后写入，标识完整包
```

仍需保留 run 根目录的 config.yaml、dataset_statistics.json 和 base_vlm。
若 manifest 中 base_checkpoint 非空，还需保留对应完整权重；迁移路径时同步更新引用。
旧版纯 adapter 导出只能初始化 VLM，不能恢复完整策略；不会伪装成成功续训。
两种格式都不保存 optimizer moments/RNG/data iterator，不能声称精确断点恢复。

Piper 继续使用 `save_adapter_only: true`，现在会保存动作侧，不再丢权重。
按原文近似参数量，30.8M fp32 LoRA 约 123 MB，633M fp32 动作侧约 2.53 GB，
因此紧凑包不是原文所称的 30 MB。准确大小以实际参数数量和 dtype 为准。

## 原文勘误与待审点结论

- PyTorch `load_state_dict(strict=True)` 成功也返回 `_IncompatibleKeys`，不是 None；
  旧文所称解包 TypeError 不是当前 QwenPI_v3 的真实 bug。
- AccessTrackedConfig 实现了 `.get()`；原文的整体不兼容判断不成立。
- 两个 optimizer 副本在 review 时已经都是 fused=False；现已合并为一个。
- 去掉 optimizer 的 VLM freeze pattern 后，requires_grad 过滤仍排除 PEFT 冻结的 base。
- PEFT 默认把 fp16/bf16 adapter 参数提升到 fp32；fp16 base + fp32 LoRA 是预期行为。
- 未迁移上游其他 bench 的 LoRA 环境变量启动器；本 fork 显式使用 YAML/dotlist。
  具体使用方式见 `docs/LoRA.md`。
- 通用和 Ascend requirements 均固定 `peft==0.21.0`，避免功能只依赖本机预装包。

## 验证范围

本次新增 `tests/test_vlm_lora_checkpoint.py`，使用 CPU 小模型与真实 PEFT 序列化，
覆盖权重及固定输入输出一致性、保存/续训/最终模型 hooks、默认/自定义名称、
完整 pt/safetensors、残缺 checkpoint 拒绝、base 来源、LR 参数组及 dtype。
不调用 train()，不下载模型，不运行正式训练脚本。

原文记录的 4 步旧 Piper 数据冒烟、新数据 321 ep / 178653 帧检查属于历史报告，
本次未重复运行。真实 Qwen + 新数据 + Ascend/DeepSpeed 多卡闭环仍需单独验证，
CPU 回归通过不能等价替代该验证。

## NPU 真机冒烟补记（2026-09-23）

上表「trainer.gradient_checkpointing 未接线导致 LoRA 激活 OOM」在 **CPU 小模型上**
验证通过，但 **NPU 真机冒烟未通过**：

- 命令：`starVLA-pi-lora-gc-smoke8p-bs8`（8 卡 × bs8，有效 batch 64，4 步）。
- 日志确认 `gradient_checkpointing_enable(use_reentrant=False)` 已调用、LoRA 已初始化。
- 结果：第一步 forward 即 **NPU OOM（30.25 / 32 GiB）**，显存曲线与未开梯度检查点前几乎一致。

**结论**：`use_reentrant=False`（非重入梯度检查点）在 **torch_npu 2.1 上静默失效**（依赖 torch
C++ autograd 的非重入 checkpoint 支持，NPU 后端未实现，故不报错、也不省显存）。`use_reentrant=True`
又因冻结 base + 可训 LoRA 的输入不兼容而不可用。

**现实边界**（本机 torch_npu 2.1 + 32G 910ProA）：
- **head-only（冻 VLM，走 no_grad）**：bs8（有效 64）✅ 正常。
- **LoRA 联训**：只能 **bs4（有效 32）**；bs8 必然 OOM。

梯度检查点这条显存优化路在本栈上不可行，后续如需恢复 bs8，只能换 torch_npu 版本或改造
`_encode_vl_hidden_states` 的 LoRA 分支（例如只对 LoRA 需要的输入做选择性保留），不再建议继续在
`gradient_checkpointing_enable` 上投入。
