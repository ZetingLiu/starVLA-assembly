"""装盒仿真数据：27 维状态/目标、五路相机；动作块长度由模型配置传入，旧调用默认16帧。"""

from numbers import Integral

from starVLA.assembly_state import assembly_state_protocol
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import (
    StateActionToTensor,
    StateActionTransform,
)


class AssemblyJoints27DataConfig:
    """完整保留 info.json 的 27 维顺序；相机顺序固定为 video0 至 video4。"""

    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    video_keys = [f"video.video{i}" for i in range(5)]
    state_keys = ["state.joints27"]
    action_keys = ["action.joints27"]
    language_keys = ["annotation.human.action.task_description"]
    action_key_dims = {"action.joints27": 27}
    state_key_dims = {"state.joints27": 27}
    observation_indices = [0]
    state_indices = [0]
    action_indices = list(range(16))

    def make_dataset(self, *, dataset_name, data_cfg, **kwargs):
        # 历史权重的配置没有协议字段，仍读取训练该权重时的原始状态。
        dataset_type = LeRobotSingleDataset
        if assembly_state_protocol(data_cfg) == "causal_v2":
            from examples.assembly.causal_dataset import CausalAssemblyDataset

            dataset_type = CausalAssemblyDataset
        return dataset_type(data_cfg=data_cfg, **kwargs)

    def modality_config_with_action_horizon(self, action_horizon):
        if isinstance(action_horizon, bool) or not isinstance(action_horizon, Integral) or action_horizon <= 0:
            raise ValueError("Assembly action_horizon 必须是正整数")
        if len(self.action_indices) == action_horizon:
            return self.modality_config()
        # 若调用者另行设置了自定义offset，不以模型长度悄悄覆盖其语义。
        if list(self.action_indices) != list(range(len(self.action_indices))):
            raise ValueError("Assembly 自定义 action_indices 与模型 action_horizon 冲突")
        return self._modality_config(list(range(action_horizon)))

    def modality_config(self):
        return self._modality_config(self.action_indices)

    def _modality_config(self, action_indices):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        # 原生 min_max 对 max == min 的维度输出 0，反归一化恢复原常量。
        # 保留固定动作维度，避免部署接口与训练标签的 27 维顺序发生变化。
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.state_keys + self.action_keys),
            StateActionTransform(
                apply_to=self.state_keys + self.action_keys,
                normalization_modes={key: "min_max" for key in self.state_keys + self.action_keys},
            ),
        ])


ROBOT_TYPE_CONFIG_MAP = {"assembly_joints27": AssemblyJoints27DataConfig()}
DATASET_NAMED_MIXTURES = {
    "assembly_train": [("train", 1.0, "assembly_joints27")],
    "assembly_val": [("val", 1.0, "assembly_joints27")],
}


class Weekend41DataConfig(AssemblyJoints27DataConfig):
    state_keys = ["state.full41"]
    action_keys = ["action.full41"]
    action_key_dims = {"action.full41": 41}
    state_key_dims = {"state.full41": 41}

    def make_dataset(self, *, dataset_name, data_cfg, **kwargs):
        from examples.assembly.weekend_dataset import WeekendDataset
        from starVLA.weekend_layout import reduced_layout
        if assembly_state_protocol(data_cfg) != "legacy_v1" or data_cfg.get("action_mode", "abs") != "abs":
            raise ValueError("41 维配置使用原始状态和绝对动作")
        if reduced_layout(data_cfg):
            from examples.assembly.weekend_reduced_dataset import WeekendReducedDataset
            return WeekendReducedDataset(data_cfg=data_cfg, **kwargs)
        return WeekendDataset(data_cfg=data_cfg, **kwargs)


ROBOT_TYPE_CONFIG_MAP["assembly_weekend41"] = Weekend41DataConfig()
for split in ("train", "validation", "test"):
    DATASET_NAMED_MIXTURES[f"assembly_weekend_{split}"] = [(split, 1.0, "assembly_weekend41")]
