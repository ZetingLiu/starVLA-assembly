"""不改样本起点、图像、动作时间轴和统计，仅在归一化后投影通道。"""
import json
from examples.assembly.weekend_dataset import WeekendDataset
from starVLA.dataloader.gr00t_lerobot.schema import DatasetMetadata
from starVLA.weekend_layout import NAMES, project_action, project_state, projected_bounds


class WeekendReducedDataset(WeekendDataset):
    def _get_metadata(self, embodiment_tag):
        info = self._get_lerobot_info_meta()
        for key in ("observation.state", "action"):
            if info["features"][key]["names"] != NAMES:
                raise ValueError(f"{key} 字段顺序与周末41维契约不符")
        metadata = super()._get_metadata(embodiment_tag)
        # 新协议的验证/测试与部署使用同一套训练统计，不写入或重算数据文件。
        if self.dataset_path.name != "train":
            train = self.dataset_path.parent / "train/meta"
            info = json.loads((train / "info.json").read_text())
            if any(info["features"][key]["names"] != NAMES for key in ("observation.state", "action")):
                raise ValueError("训练统计的具名维度不匹配")
            stats = json.loads((train / "stats.json").read_text())
            value = metadata.model_dump()
            for kind, key in (("state", "observation.state"), ("action", "action")):
                value["statistics"][kind]["full41"] = {s: stats[key][s] for s in ("min", "max", "mean", "std", "q01", "q99")}
            metadata = DatasetMetadata.model_validate(value)
        bounds = metadata.statistics.action["full41"].model_dump()
        projected_bounds({"action": bounds}, "action")
        return metadata

    def _pack_sample(self, data):
        sample = super()._pack_sample(data)
        sample["state"] = project_state(sample["state"])
        sample["action"] = project_action(sample["action"])
        return sample
