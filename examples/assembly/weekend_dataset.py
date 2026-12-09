"""周末 41 维装盒示范。过滤的是观测起点，Parquet 和视频始终按原索引读取。"""
import json
from pathlib import Path

import numpy as np
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset
from starVLA.dataloader.gr00t_lerobot.schema import DatasetMetadata, LeRobotModalityMetadata


class WeekendDataset(LeRobotSingleDataset):
    def _get_lerobot_modality_meta(self):
        vector = dict(start=0, end=41, absolute=True, dtype="float32")
        return LeRobotModalityMetadata.model_validate({
            "state": {"full41": dict(vector, original_key="observation.state")},
            "action": {"full41": dict(vector, original_key="action")},
            "video": {f"video{i}": {"original_key": f"observation.images.video{i}"} for i in range(5)},
            "annotation": {"human.action.task_description": {"original_key": "task_index"}},
        })

    def _get_metadata(self, embodiment_tag):
        info = self._get_lerobot_info_meta()
        features = info["features"]
        stats = json.loads((self.dataset_path / "meta/stats.json").read_text())
        statistics = {}
        modalities = {"video": {}}
        for kind, key in (("state", "observation.state"), ("action", "action")):
            if features[key]["shape"] != [41] or info["fps"] != 30:
                raise ValueError(f"周末数据应为 30 Hz、41 维：{key}")
            modalities[kind] = {"full41": dict(absolute=True, rotation_type=None, shape=[41], continuous=True)}
            statistics[kind] = {"full41": {s: stats[key][s] for s in ("min", "max", "mean", "std", "q01", "q99")}}
        for key, meta in self._get_lerobot_modality_meta().video.items():
            h, w, c = features[meta.original_key]["shape"]
            modalities["video"][key] = dict(resolution=[w, h], channels=c, fps=info["fps"])
        return DatasetMetadata(statistics=statistics, modalities=modalities, embodiment_tag=embodiment_tag)

    def _get_all_steps(self):
        ids = self.trajectory_ids
        lengths = dict(zip(ids, self.trajectory_lengths))
        seeds = json.loads((self.dataset_path / "seeds.json").read_text())
        if sorted(ids) != list(range(len(seeds))) or len(set(seeds)) != len(seeds):
            raise ValueError("seeds.json 与轨迹编号不匹配")
        self.visual_starts = None
        if self.dataset_name == "train" and self.data_cfg.get("filter_startup_images", False):
            rows = json.loads(Path(self.data_cfg.startup_screen).read_text())
            flagged = {}
            for row in rows:
                if row["split"] != "train":
                    continue
                key = (row["seed"], row["camera"])
                if key in flagged:
                    raise ValueError(f"重复筛查记录：{key}")
                flagged[key] = row["flagged"]
            if {seed for seed, _ in flagged} != set(seeds):
                raise ValueError("训练种子与筛查清单不一致")
            self.visual_starts = {}
            for ep in ids:
                n = int(lengths[ep])
                base = np.arange(n)
                keep = np.ones(n, dtype=bool)
                for key in self.modality_keys["video"]:
                    camera = int(key.removeprefix("video.video"))
                    bad = flagged[seeds[ep], camera]
                    if any(f < 0 or f >= n for f in bad):
                        raise ValueError(f"筛查帧越过轨迹 {ep} 边界")
                    # 当前 _pack_sample 每个机位只打包解码序列的第 0 项。
                    for offset in self.delta_indices[key][:1]:
                        # 与 get_video 相同：历史和未来越界时重复最近的边界帧。
                        keep &= ~np.isin(np.clip(base + offset, 0, n - 1), bad)
                if not keep.any():
                    raise ValueError(f"过滤会排除整条轨迹 {ep}，请检查观测窗口")
                self.visual_starts[ep] = base[keep]
        return [(ep, int(t)) for ep in ids for t in
                (self.visual_starts[ep] if self.visual_starts is not None else range(lengths[ep]))]
