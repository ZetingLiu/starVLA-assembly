"""周末数据的具名投影。磁盘与 FunSim 保持 41 维，模型使用 S22/A36。"""
import numpy as np

LAYOUT = "s22_a36_v1"
TCP = [f"JJ_{side}1_Link.tcp.{axis}" for side in "LR" for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")]
ARMS = [f"{side}{i}" for side in "LR" for i in range(1, 7)]
JAWS = ["JJ_L1", "JJ_L2", "JJ_R1", "JJ_R2"]
CUPS = ["XPR1", "XPR2", "XPL1", "XPL2", "XPL3"]
NAMES = TCP + ARMS + JAWS + [x + ".enabled" for x in CUPS] + ["WAIST"] + CUPS
FIXED = [26, 27, 28, 29, 35]
STATE_INDICES = [i for i in range(14, 41) if i not in FIXED]
ACTION_INDICES = [i for i in range(41) if i not in FIXED]
STATE_NAMES = [NAMES[i] for i in STATE_INDICES]
ACTION_NAMES = [NAMES[i] for i in ACTION_INDICES]


def reduced_layout(data_cfg):
    value = data_cfg.get("weekend_layout")
    if value not in (None, LAYOUT):
        raise ValueError(f"未知周末维度协议：{value}")
    return value == LAYOUT


def validate_config(cfg):
    if not reduced_layout(cfg.datasets.vla_data):
        return
    a = cfg.framework.action_model
    if (cfg.framework.name, a.state_dim, a.action_dim, a.action_horizon) != ("QwenPI_v3", 22, 36, 50):
        raise ValueError("s22_a36_v1 只接受 QwenPI_v3 的 S22/A36/H50")
    if cfg.datasets.vla_data.data_mix != "assembly_weekend_train":
        raise ValueError("s22_a36_v1 要求既有周末训练分集")


def project_state(values):
    if values.shape[-1] != 41:
        raise ValueError("原始状态必须为41维")
    return values[..., STATE_INDICES]


def project_action(values):
    if values.shape[-1] != 41:
        raise ValueError("原始动作必须为41维")
    return values[..., ACTION_INDICES]


def expand_action(values):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (50, 36) or not np.isfinite(values).all():
        raise ValueError("模型必须返回50×36有限物理动作")
    result = np.zeros((50, 41), dtype=np.float32)
    result[:, ACTION_INDICES] = values
    return result


def projected_bounds(stats, kind):
    indices = STATE_INDICES if kind == "state" else ACTION_INDICES
    # 统计文件有意保留原始41维，以便逐项追溯；切片后与模型形状一致。
    bounds = {k: np.asarray(stats[kind][k], dtype=np.float32) for k in ("min", "max")}
    if any(v.shape != (41,) or not np.isfinite(v).all() for v in bounds.values()):
        raise ValueError(f"{kind} 必须提供原始41维训练统计")
    if kind == "action" and any(np.any(v[FIXED] != 0) for v in bounds.values()):
        raise ValueError("夹爪或腰部出现非零目标，不能使用固定零回填")
    return {k: v[indices] for k, v in bounds.items()}
