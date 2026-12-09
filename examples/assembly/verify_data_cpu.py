"""仅 CPU 检验装盒数据接入，并写入训练集归一化缓存。"""
import json
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from starVLA.dataloader.lerobot_datasets import get_vla_dataset
from starVLA.dataloader.gr00t_lerobot.datasets import _save_stats_cache

ROOT = Path('/data/zetingliu_6000d')
REPO = ROOT / 'starVLA-assembly'
AUDIT = ROOT / 'analysis/assembly_20261124_descriptive/quality'
DATA = ROOT / 'datasets/assembly_stream30_joints27'


def main():
    # 验证集也使用训练集统计，避免把验证数据泄漏进训练归一化。
    stats = json.loads((AUDIT / 'recomputed_train_stats.json').read_text())
    stats = {key: {field: values[field] for field in ('mean', 'std', 'min', 'max', 'q01', 'q99')}
             for key, values in stats.items()}
    for split in ('train', 'val'):
        assert (DATA / split / 'meta/modality.json').is_file(), f'{split} 数据视图未准备好'
        _save_stats_cache(DATA / split / 'meta/stats_gr00t.json', {'mode': 'abs'}, stats)
    config = OmegaConf.load(REPO / 'examples/assembly/train_files/qwenpi_v3_assembly_lora.yaml')
    result = {'normalization_source': str(AUDIT / 'recomputed_train_stats.json'), 'splits': {}}
    for split in ('train', 'val'):
        cfg = OmegaConf.create(OmegaConf.to_container(config.datasets.vla_data, resolve=True))
        cfg.data_mix = f'assembly_{split}'
        ds = get_vla_dataset(cfg, mode=split)
        native = ds.datasets[0]
        ids = native.trajectory_ids.tolist()
        checks = []
        for episode in [ids[0], ids[len(ids)//2], ids[-1]]:
            length = int(native.trajectory_lengths[native.get_trajectory_index(episode)])
            for base_index in [0, length-16]:
                raw = native.get_step_data(episode, base_index)
                raw_action = np.asarray(raw['action.joints27']).copy()
                transformed = native.transforms(raw)
                sample = native._pack_sample(transformed)
                assert sample['action'].shape == (16, 27), sample['action'].shape
                assert sample['state'].shape == (1, 27), sample['state'].shape
                assert len(sample['image']) == 5
                assert all(im.size == (224, 224) for im in sample['image'])
                assert np.isfinite(sample['action']).all() and np.isfinite(sample['state']).all()
                assert sample['lang'] == 'Place the charging cable and charger into the phone box'
                mn=np.asarray(stats['action']['min']);mx=np.asarray(stats['action']['max'])
                recovered = (sample['action']+1)/2*(mx-mn)+mn
                err=float(np.max(np.abs(recovered-raw_action)))
                assert err < 1e-6, err
                checks.append({'episode': int(episode), 'frame': base_index, 'action_shape': list(sample['action'].shape),
                               'state_shape':list(sample['state'].shape),'cameras':len(sample['image']), 'roundtrip_abs_max':err})
        for index in range(200):
            _,episode,frame=ds.sample_step(index)
            length=int(native.trajectory_lengths[native.get_trajectory_index(episode)])
            assert frame+15 < length
        result['splits'][split] = {'episodes':len(ids),'episode_ids':ids, 'frames':len(native),
                                   'complete_chunk_starts':int(ds.dataset_lengths.sum()), 'checks':checks}
    assert not set(result['splits']['train']['episode_ids']) & set(result['splits']['val']['episode_ids'])
    (AUDIT/'native_loader_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
