"""使用真实数采和 H50 训练加载器核对状态时序、动作标签及历史权重兼容性。"""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, Subset

from starVLA.dataloader.lerobot_datasets import collate_fn, get_vla_dataset
from starVLA.training.trainer_utils.config_tracker import wrap_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    cfg = OmegaConf.load(repo / "benchmarks/assembly/full4-descent/recipe-bs8.yaml")
    assert cfg.datasets.vla_data.assembly_state_protocol == "causal_v2"
    checks = []
    for split, episodes in (("train", (0, 1)), ("val", (8, 9))):
        cfg.datasets.vla_data.data_mix = f"assembly_{split}"
        old = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        del old.datasets.vla_data.assembly_state_protocol
        current = get_vla_dataset(wrap_config(cfg).datasets.vla_data, action_horizon=50)
        legacy = get_vla_dataset(wrap_config(old).datasets.vla_data, action_horizon=50)
        native = current.datasets[0]
        old_native = legacy.datasets[0]
        root = Path(cfg.datasets.vla_data.data_root_dir) / split
        for episode in episodes:
            actions = np.stack(pq.read_table(root / f"data/chunk-000/file-{episode:03d}.parquet", columns=["action"])["action"].to_pylist())
            transitions = np.flatnonzero(np.any(np.diff(actions[:, 16:21], axis=0) != 0, axis=1)) + 1
            assert len(transitions) == 4
            # 乱序访问跨开关、跨 episode，不依赖上一次 __getitem__ 的读数。
            frame_indices = [*transitions[::-1], 0, int(transitions[0] + 1), 50]
            for t in map(int, frame_indices):
                data = native.get_step_data(episode, t)
                previous = old_native.get_step_data(episode, t)
                x = data["state.joints27"][0]
                original = previous["state.joints27"][0]
                expected_switches = actions[t - 1, 16:21] if t else np.zeros(5)
                np.testing.assert_array_equal(x[16:21], expected_switches)
                np.testing.assert_array_equal(original[16:21], actions[t, 16:21])
                np.testing.assert_array_equal(x[:16], original[:16])
                np.testing.assert_array_equal(x[21:], original[21:])
                np.testing.assert_array_equal(data["action.joints27"], actions[t:t + 50])
                transformed = native.transforms(data)
                sample = native._pack_sample(transformed)
                before = old_native._pack_sample(old_native.transforms(previous))
                assert sample["state"].shape == (1, 27)
                np.testing.assert_array_equal(sample["state"][:, 12:16], np.zeros((1, 4)))
                for channels in (slice(None, 12), slice(21, None)):
                    expected = np.clip(before["state"][:, channels], -1, 1)
                    np.testing.assert_array_equal(sample["state"][:, channels], expected)
                assert np.all(np.abs(sample["state"]) <= 1)
                if t == 50:
                    edge_state = transformed["state.joints27"].clone()
                    edge_state[0, :2] = -1.01
                    edge_state[0, 2] = 1.01
                    edge = native._pack_sample({**transformed, "state.joints27": edge_state})
                    np.testing.assert_array_equal(edge["state"][0, :3], [-1., -1., 1.])
                    bins = np.digitize(edge["state"], np.linspace(-1, 1, 257)[:-1]) - 1
                    assert bins.min() == 0 and bins.max() == 255
                np.testing.assert_array_equal(sample["action"], before["action"])
                assert sample["lang"] == before["lang"]
                assert len(sample["image"]) == len(before["image"]) == 5
                for a, b in zip(sample["image"], before["image"]):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                checks.append(dict(split=split, episode=episode, frame=t, observed_switches=x[16:21].tolist(),
                                   labeled_switches=actions[t, 16:21].tolist()))

        # 正式训练的入口会在子进程中随机选轨迹和帧，这里走相同的 __getitem__。
        if split == "train":
            indices = [2, 0, 1, 2, 0, 1]
            loader = DataLoader(Subset(current, indices), batch_size=1, num_workers=2,
                                multiprocessing_context="spawn", collate_fn=collate_fn, timeout=90)
            for index, (worker,) in zip(indices, loader, strict=True):
                parent = current[index]
                np.testing.assert_array_equal(parent["state"], worker["state"])
                np.testing.assert_array_equal(parent["action"], worker["action"])
                assert worker["action"].shape == (50, 27)
                np.testing.assert_array_equal(worker["state"][:, 12:16], np.zeros((1, 4)))

    report = {"state_protocol": "causal_v2", "horizon": 50, "old_config_without_protocol": "legacy_v1",
              "spawn_training_loader": "passed", "workers": 2, "out_of_range_codebook": "0..255",
              "checked_samples": len(checks), "samples": checks}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2)+"\n")
    print(f"通过 {len(checks)} 个真实样本的对照检查，spawn worker 通过。")


if __name__ == "__main__":
    main()
