"""CPU-only checks of actual Piper samples; no model training is launched."""

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from starVLA.dataloader.lerobot_datasets import get_vla_dataset


cfg = OmegaConf.load("examples/piper/train_files/starvla_piper_1027_8gpu_lora.yaml")
mixture = get_vla_dataset(cfg.datasets.vla_data)
dataset = mixture.datasets[0]
assert len(dataset.trajectory_ids) == 140
assert int(dataset.trajectory_lengths.sum()) == 345168
assert len(dataset) == 345168, len(dataset)

checks = []
for episode in (0, 1, 69, 125, 126, 139):
    length = int(dataset.trajectory_lengths[dataset.get_trajectory_index(episode)])
    for base in (0, length // 2, length - 1):
        sample = dataset.get_step_data(episode, base)
        for key in dataset.modality_keys["action"] + dataset.modality_keys["state"]:
            array = np.asarray(sample[key])
            assert np.isfinite(array).all(), (episode, base, key)
        checks.append([episode, base])

for index in range(3):
    sample = mixture[index]
    action = np.asarray(sample["action"])
    state = np.asarray(sample["state"])
    assert action.shape == (8, 7), action.shape
    assert state.size == 7, state.shape
    assert np.isfinite(action).all() and np.isfinite(state).all()
    assert len(sample["image"]) == 2, len(sample["image"])
    assert sample["lang"], sample["lang"]
    print("VLA_SAMPLE", index, action.shape, state.shape,
          [np.asarray(image).shape for image in sample["image"]], sample["lang"])

result = {"episodes": 140, "frames": 345168, "checked_episode_frames": checks,
          "action_shape": [8, 7], "cameras": ["main", "wrist"],
          "effective_batch_size": 8 * cfg.datasets.vla_data.per_device_batch_size,
          "max_steps": cfg.trainer.max_train_steps,
          "note": "No held-out split; upstream eval consumes a train batch. No GPU training performed."}
Path("/home/hello/vla/starVLA_setup/piper_1027_data_check.json").write_text(json.dumps(result, indent=2))
print("DATA_CHECK_OK", json.dumps(result))
