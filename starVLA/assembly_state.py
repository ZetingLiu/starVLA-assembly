"""装盒策略共用的归一化状态协议，供训练加载器和模型推理入口使用。"""

import numpy as np


def assembly_state_protocol(data_cfg):
    version = (data_cfg or {}).get("assembly_state_protocol", "legacy_v1")
    if version not in ("legacy_v1", "causal_v2"):
        raise ValueError(f"未知装盒状态协议 {version!r}")
    return version


def causal_normalized_state(state):
    """接受归一化后的 27 维状态，保留调用方原数组。"""
    state = np.asarray(state)
    if not state.shape or state.shape[-1] != 27 or not np.isfinite(state).all():
        raise ValueError("装盒状态应为末维 27 且所有读数有限的数组")
    # 新观测可超出训练极值，裁剪避免生成训练未见的负编号。
    state = np.clip(state, -1, 1)
    # 四个 JJ 位置的微小抖动在 min/max 归一化后会被放大。
    state[..., 12:16] = 0
    return state


def switch_events(actions, switch_columns):
    """返回 (帧号, 当帧发生切换的通道)，只在同一条轨迹内部比较。"""
    columns = np.asarray(switch_columns, dtype=int)
    changed = np.diff(actions[:, columns], axis=0) != 0
    for i in np.flatnonzero(changed.any(axis=1)):
        yield int(i + 1), columns[changed[i]]
