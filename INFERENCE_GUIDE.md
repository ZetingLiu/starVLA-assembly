# Piper 充电器抓取策略 —— 推理使用说明

本策略基于 StarVLA（QwenPI_v3 框架），任务是 **Piper-X 机械臂抓取充电器**（单任务）。
模型 = 冻结的 VLM 基座（Qwen3-VL-4B）+ LoRA 适配器 + Flow-Matching 动作头。

---

## 一、交付物清单

| 文件 | 说明 |
|---|---|
| `Qwen3-VL-4B-Instruct.tar` | VLM 基座（冻结，8.3G），解压得到 `Qwen3-VL-4B-Instruct/` |
| `lora-10k-compact.tar` | LoRA 10k 检查点（紧凑包，2.5G），解压得到 `steps_10000_vlm_lora_adapter/` |
| `dataset_statistics.json` | 归一化统计（state/action 的 min/max）|

解压：

```bash
tar -xf Qwen3-VL-4B-Instruct.tar
tar -xf lora-10k-compact.tar
```

得到两个目录：`Qwen3-VL-4B-Instruct/`（基座）和 `steps_10000_vlm_lora_adapter/`（紧凑包）。

---

## 二、环境要求

- StarVLA 代码库（本仓库，含 `deployment/`、`starVLA/` 两个包）
- Python 3.10；PyTorch（NPU 用 2.1 + torch_npu，GPU 用 CUDA 版均可）
- `transformers`（需支持 Qwen3-VL，≥4.51）、`peft`、`diffusers`、`accelerate`、`safetensors`
- 依赖清单见仓库 `requirements.txt`（GPU）或 `requirements-ascend-npu.txt`（NPU）

基座模型路径要能对上：紧凑包里的 `adapter_config.json` 写的是
`base_model_name_or_path: ./playground/Pretrained_models/Qwen3-VL-4B-Instruct`，
即解压后的基座目录放到仓库的 `playground/Pretrained_models/` 下（或改配置指到你的实际路径）。

---

## 三、最小推理代码

```python
import numpy as np
from PIL import Image
from deployment.model_server.policy_wrapper import PolicyServerWrapper

# 1. 加载模型（device 按实际填 "cuda" 或 "npu"）
wrapper = PolicyServerWrapper(
    "steps_10000_vlm_lora_adapter",   # 紧凑包目录
    device="cuda",
)

# 2. 构造一次推理输入
sample = {
    "image": [main_img, wrist_img],   # List[PIL.Image]，两个相机
    "lang": "Pick up the charger from the table and place it fully into the recessed slot in the box.",
    "state": state_norm,              # np.ndarray shape (1, 7)，已归一化到 [-1,1]
}

# 3. 推理，返回物理动作（已自动反归一化）
out = wrapper.predict_action([sample])   # {"actions": np.ndarray (1, 8, 7)}
actions = out["actions"][0]              # (8, 7)：未来 8 步的 7 维绝对关节角
first_action = actions[0]                # 第 1 步动作，下发给机械臂
```

---

## 四、输入 / 输出格式

### 输入

| 字段 | 类型 | 说明 |
|---|---|---|
| `image` | `List[PIL.Image]` | **2 张图，顺序必须 main（全局相机）+ wrist（腕部相机）**，任意分辨率（内部会 resize 到 224）|
| `lang` | `str` | 任务指令文本 |
| `state` | `np.ndarray (1, 7)` | 7 维本体感知（joint1..6 + 夹爪宽度），**必须归一化到 [-1,1]** |

### 输出

- `actions`：形状 `(B, 8, 7)`。
- **8 = action_horizon**（一次预测未来 8 步）；**7 = joint1..6 + gripper**。
- 是**绝对关节角**（不是增量、不是末端位姿），已反归一化到物理单位，可直接当关节目标下发。

---

## 五、归一化（关键，最容易踩坑）

### state 归一化（喂进去之前，调用方自己做）

```
x_norm = 2 * (x - state.min) / (state.max - state.min) - 1
```

`state.min` / `state.max`（各 7 维）在 `dataset_statistics.json` 的
`new_embodiment.state.min` / `new_embodiment.state.max` 里。

### action 反归一化（`PolicyServerWrapper` 已自动做，不用管）

`predict_action` 内部会拿 `new_embodiment.action.min/max` 把归一化动作映射回物理单位。

---

## 六、部署注意（重要）

1. **闭环执行**：每步取 `actions[0]` 下发，然后**重新观测**（拿新 state）再推理下一步。不要一次性把 8 步全执行完。
2. **停止条件**：训练数据里每个 episode 末尾有一段「归零位」（action 全零 + 夹爪张到最大）。**真机部署必须加停止判定**：连续 N 次输出的动作块接近全零，就判定任务完成、停止推理。
3. **动作是绝对关节角**，直接下发即可；机器人型号需匹配 Piper-X（6 自由度臂 + 夹爪）。

---

## 七、参考

- 加载 / 推理包装：`deployment/model_server/policy_wrapper.py`（`PolicyServerWrapper`）
- 离线回放示例：`examples/piper/eval_files/offline_rollout_compare.py`
- 训练配方：`examples/piper/train_files/starvla_piper_charger_lora.yaml`
- 数据配置：`examples/piper/train_files/data_registry/data_config.py`
