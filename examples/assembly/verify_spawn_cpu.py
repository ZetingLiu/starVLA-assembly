"""父进程预解码后，以 spawn worker 读取真实 Assembly 数据。"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['NO_ALBUMENTATIONS_UPDATE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import json
import pickle
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from starVLA.dataloader.lerobot_datasets import get_vla_dataset,collate_fn
from starVLA.training.trainer_utils.config_tracker import wrap_config

ROOT=Path('/data/zetingliu_6000d/starVLA-assembly')
OUT=Path('/data/zetingliu_6000d/analysis/assembly_20261124_descriptive/quality/spawn_cpu_validation.json')

def worker_check(worker_id):
    import sys
    assert 'starVLA.training.train_starvla' not in sys.modules, 'worker 不应初始化原生 Accelerator'


def main():
    torch.multiprocessing.set_start_method('spawn',force=True)
    cfg=OmegaConf.load(ROOT/'examples/assembly/train_files/qwenpi_v3_assembly_lora.yaml')
    tracked=wrap_config(cfg)
    dataset=get_vla_dataset(tracked.datasets.vla_data)
    # 父进程先执行真实视频解码、torch归一化和CPU矩阵计算，模拟验证集预加载。
    prepared=[dataset[i] for i in range(4)]
    _=torch.randn(128,128) @ torch.randn(128,128)
    payload=pickle.dumps(dataset,protocol=pickle.HIGHEST_PROTOCOL)
    restored=pickle.loads(payload)
    assert restored.data_cfg.data_mix=='assembly_train'
    assert restored.datasets[0].data_cfg.include_state
    assert len(restored)==len(dataset)
    loader=DataLoader(dataset,batch_size=2,num_workers=2,persistent_workers=False,
                      collate_fn=collate_fn,multiprocessing_context='spawn',timeout=90,
                      worker_init_fn=worker_check)
    started=time.perf_counter();iterator=iter(loader);batch=next(iterator)
    elapsed=time.perf_counter()-started
    for sample in batch:
        assert sample['action'].shape==(16,27)
        assert sample['state'].shape==(1,27)
        assert len(sample['image'])==5
        assert np.isfinite(sample['action']).all()
    # 和父进程同index输入完全一致，证明序列化没有改变样本语义。
    for actual,expected in zip(batch,prepared[:2]):
        assert np.array_equal(actual['action'],expected['action'])
        assert np.array_equal(actual['state'],expected['state'])
        assert all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(actual['image'],expected['image']))
    iterator._shutdown_workers()
    result={'test_type':'real native dataset + AccessTrackedConfig + parent AV/torch prework + 2 spawn CPU workers',
            'pickle_roundtrip':True,'pickle_bytes':len(payload),'worker_accelerator_import_absent':True,
            'batch_size':len(batch),'first_batch_s':elapsed,'parent_worker_samples_equal':True,
            'action_shape':[16,27],'state_shape':[1,27],'cameras':5}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
