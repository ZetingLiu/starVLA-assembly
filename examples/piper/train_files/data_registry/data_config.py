"""Piper (AgileX) charger pick-place — data config, embodiment tags, and mixtures.

Auto-discovered by ``starVLA.dataloader.gr00t_lerobot.registry.discover_and_merge``.

Dataset facts (verified against meta/info.json + the raw parquet, not assumed):
  robot_type : piper-x
  layout     : LeRobot v3.0  (meta/episodes/*.parquet, meta/tasks.parquet)
  episodes   : 300 | frames: 136800 | fps: 30 | single task
  state      : 7  = joint1..joint6 + gripper_position
  action     : 7  = joint1..joint6 + gripper_command_position  (ABSOLUTE joint targets)
  cameras    : observation.images.main, observation.images.wrist  (480x640x3)

``action`` is absolute, not a delta: its per-dim ranges match ``observation.state``
almost exactly (e.g. dim0 [-0.5710, 1.0136] vs [-0.5710, 1.0135]), so the training
yaml must set ``action_mode: abs`` and NOT the vestigial ``action_type`` key.
"""

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag


# ---------------------------------------------------------------------------
# DataConfig
# ---------------------------------------------------------------------------
class PiperChargerDataConfig:
    # Joint-space 6-DoF arm + gripper; does not match FRANKA/ALOHA action spaces,
    # so it gets its own embedding head.
    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT

    video_keys = [
        "video.main",
        "video.wrist",
    ]
    state_keys = [
        "state.joint_positions",
        "state.gripper_position",
    ]
    action_keys = [
        "action.joint_positions",
        "action.gripper_position",
    ]
    language_keys = ["annotation.human.action.task_description"]

    # REQUIRED because our keys are NON-UNIFORM (6 + 1). PolicyNormProcessor
    # otherwise tries to infer per-key dims as D_total / n_keys, gets 7 / 2 = 3.5
    # and raises:
    #   ValueError: Cannot infer per-key dims for modality='action':
    #   D_total=7 is not evenly divisible by n_keys=2
    # LIBERO does not hit this because it uses seven 1-dim keys.
    # Keys are FULL keys, with the `action.` / `state.` prefix.
    action_key_dims = {
        "action.joint_positions": 6,
        "action.gripper_position": 1,
    }
    state_key_dims = {
        "state.joint_positions": 6,
        "state.gripper_position": 1,
    }

    observation_indices = [0]
    state_indices = [0]
    action_indices = list(range(8))  # == framework.action_model.action_horizon

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys + self.action_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={k: "min_max" for k in self.state_keys},
                ),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={k: "min_max" for k in self.action_keys},
                ),
            ]
        )


# ---------------------------------------------------------------------------
# REQUIRED top-level exports — names matter, do not rename.
# ---------------------------------------------------------------------------
ROBOT_TYPE_CONFIG_MAP = {
    "piper_x": PiperChargerDataConfig(),
}

# Derived automatically from each DataConfig's ``embodiment_tag`` classvar
# (see registry._derive_tag_map) and applied after all benches load, so this
# stays empty on purpose — a non-empty dict here is only a legacy override.
ROBOT_TYPE_TO_EMBODIMENT_TAG = {}


DATASET_NAMED_MIXTURES = {
    "piper_rawdata_1027": [
        ("rawdata_1027", 1.0, "piper_x"),
    ],
    # mixture_name : list of (dataset_subdir, weight, robot_type_string)
    # dataset_subdir is RELATIVE to yaml.datasets.vla_data.data_root_dir
    "piper_charger": [
        ("piper_charger_300", 1.0, "piper_x"),
    ],
    # Same robot/task (piper-x single-task), larger 2026-09-22 collection (321 ep / 178653 frames).
    "piper_charger_mixed": [
        ("lerobot_mixed_922", 1.0, "piper_x"),
    ],
}
