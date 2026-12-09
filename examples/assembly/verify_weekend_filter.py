"""核对当前 H50 配方的全部候选起点、分集，以及一段真实图像和动作。"""
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.dataset as pads
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from starVLA.dataloader.lerobot_datasets import get_vla_dataset


def main():
    cfg = OmegaConf.load(Path(__file__).parent / "train_files/weekend41_h50.yaml")
    data = cfg.datasets.vla_data
    root = Path(data.data_root_dir)
    horizon = cfg.framework.action_model.action_horizon
    screen = json.loads(Path(data.startup_screen).read_text())
    bad = {(r["seed"], t) for r in screen if r["split"] == "train" for t in r["flagged"]}
    mix = get_vla_dataset(data, action_horizon=horizon)
    ds = mix.datasets[0]
    seeds = json.loads((root / "train/seeds.json").read_text())
    ends = pads.dataset(root / "train/meta/episodes", format="parquet").to_table(
        columns=["episode_index", "dataset_from_index", "dataset_to_index", "length"]).to_pylist()
    pos = 0
    for ep, row in enumerate(sorted(ends, key=lambda r: r["episode_index"])):
        n = row["length"]
        assert (ep, pos, pos+n) == (row["episode_index"], row["dataset_from_index"], row["dataset_to_index"])
        expected = [t for t in range(n-horizon+1) if (seeds[ep], t) not in bad]
        np.testing.assert_array_equal(mix._eligible_starts[0][ep], expected)
        pos += n
    assert pos == 298743 and len(ends) == 98 and len(bad) == 147 and len(mix) == 293794
    for index in range(1000):
        _, ep, t = mix.sample_step(index)
        assert t in mix._eligible_starts[0][ep] and (seeds[ep], t) not in bad

    ep = seeds.index(54003)
    t = int(mix._eligible_starts[0][ep][0])
    assert (54003, 0) in bad and t == 1
    sample = ds.get_step_data(ep, t)
    meta = ds.trajectory_ids_to_metadata[ep]
    file = ds.dataset_path / ds.data_path_pattern.format(
        chunk_index=meta['data/chunk_index'], file_index=meta['data/file_index'])
    table = pq.read_table(file, columns=['frame_index','timestamp','action'], filters=[('episode_index','=',ep)]).slice(t,horizon)
    np.testing.assert_array_equal(table['frame_index'].to_numpy(), np.arange(t,t+horizon))
    np.testing.assert_allclose(table['timestamp'].to_numpy(), np.arange(t,t+horizon)/30, atol=1e-6)
    np.testing.assert_array_equal(sample['action.full41'], np.array(table['action'].to_pylist(),dtype=np.float32))
    for key in ds.modality_keys['video']:
        with av.open(str(ds.get_video_path(ep,key.split('.')[1]))) as video:
            frames = video.decode(video=0)
            next(frames)
            np.testing.assert_array_equal(sample[key][0], next(frames).to_ndarray(format='rgb24'))
    for split, count in [('validation',10),('test',18)]:
        data.data_mix = f'assembly_weekend_{split}'
        other = get_vla_dataset(data, mode='eval', action_horizon=horizon).datasets[0]
        assert other.visual_starts is None and len(other.trajectory_ids) == count
    assert not any(54002 in json.loads((root/s/'seeds.json').read_text()) for s in ('train','validation','test'))
    print('PASS: all start sets, 1000 sampler draws, split isolation, seed 54003 frame 1 five RGB views, raw actions 1..50')


if __name__ == '__main__':
    main()
