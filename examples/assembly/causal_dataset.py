"""从数采文件构造决策前可见的装盒状态；动作标签沿用数据集。"""

from starVLA.assembly_state import causal_normalized_state
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset


class CausalAssemblyDataset(LeRobotSingleDataset):
    def get_step_data(self, trajectory_id, base_index):
        data = super().get_step_data(trajectory_id, base_index)
        # 专家命令先写入记录，再进行物理步。五个开关在同帧已含下一条命令。
        # 训练使用同一 episode 的上一条动作。场景复位时五个吸盘全关。
        state = data["state.joints27"].copy()
        if base_index == 0:
            state[0, 16:21] = 0
        else:
            previous_action = self.curr_traj_data["action"].iat[base_index - 1]
            state[0, 16:21] = previous_action[16:21]
        data["state.joints27"] = state
        return data

    def _pack_sample(self, data):
        sample = super()._pack_sample(data)
        if "state" in sample:
            sample["state"] = causal_normalized_state(sample["state"])
        return sample
