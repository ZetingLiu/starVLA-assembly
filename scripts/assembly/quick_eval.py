"""Assembly 的固定 40 样本、单种子、H=16 checkpoint 离线比较。"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
RUN = Path('/data/zetingliu_6000d/checkpoints/starvla_assembly/assembly-qwenpi-v3-4gpu-bs16-ga1-lr1e-4-20261125-r3')
DATA = Path('/data/zetingliu_6000d/datasets/assembly_stream30_joints27')
CANDIDATES = {'step27000': RUN/'checkpoints/steps_27000_vlm_lora_adapter',
              'final30000': RUN/'final_model/vlm_lora_adapter'}
SEED = 42
H = 16
JOINTS = list(range(12)) + [21]
END_EFFECTOR = [12,13,14,15,22,23,24,25,26]
FLAGS = [16,17,18,19,20]
ACTIVE_FLAGS = [17,19]


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(4*1024*1024):
            h.update(block)
    return h.hexdigest()


def identity(path, content=True):
    path = Path(path)
    stat = path.stat()
    out = {'path': str(path.resolve()), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if content:
        out['sha256'] = sha(path)
    return out


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(output):
    import numpy as np
    import pyarrow.dataset as pads
    from omegaconf import OmegaConf
    from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset
    from deployment.model_server.policy_norm_processor import PolicyNormProcessor
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    cfg = OmegaConf.load(RUN/'config.full.yaml')
    cfg.datasets.vla_data.data_mix = 'assembly_val'
    ds = make_LeRobotSingleDataset(DATA, 'val', 'assembly_joints27', data_cfg=cfg.datasets.vla_data)
    ds.transforms.eval()
    ids = sorted(map(int, ds.trajectory_ids))
    assert ids == [8,9,19,41,60,68,71,82,94,96]
    table = pads.dataset(str(DATA/'val/data'), format='parquet').to_table(
        columns=['episode_index','frame_index','action'], filter=pads.field('episode_index').isin(ids)).to_pandas()
    stats = json.loads((RUN/'dataset_statistics.json').read_text())['new_embodiment']
    mn, mx = np.array(stats['action']['min']), np.array(stats['action']['max'])
    scale = (mx-mn)/2
    names = json.loads((DATA/'val/meta/info.json').read_text())['features']['action']['names']
    assert [names[i] for i in JOINTS] == [f'L{i}' for i in range(1,7)]+[f'R{i}' for i in range(1,7)]+['WAIST']
    norm = PolicyNormProcessor(str(CANDIDATES['step27000']))
    manifest, truths, normalized, states = [], [], [], []
    data_dir = output/'samples'
    data_dir.mkdir()
    for episode in ids:
        rows = table[table.episode_index == episode].sort_values('frame_index')
        actions = np.stack(rows.action.to_numpy())
        frames = rows.frame_index.to_numpy()
        assert np.array_equal(frames, np.arange(len(frames)))
        assert len(actions) == int(ds.trajectory_lengths[ds.get_trajectory_index(episode)])
        continuous = JOINTS + [i for i in END_EFFECTOR if scale[i] > 0]
        changing = np.flatnonzero(np.max(np.abs(np.diff(actions[:,continuous],axis=0))/scale[continuous],axis=1)>1e-5)
        assert len(changing)>0, f'episode {episode} 没有可识别的动作执行阶段'
        start, end = int(changing[0]), min(int(changing[-1]+1),len(actions)-1)
        anchors = np.linspace(start, end-H+1, 4, dtype=int)
        assert end-start+1 >= H+3 and len(set(anchors)) == 4
        for frame in anchors:
            raw = ds.get_step_data(episode, int(frame))
            truth = np.asarray(raw['action.joints27']).copy()
            raw_state = np.asarray(raw['state.joints27']).copy()
            sample = ds._pack_sample(ds.transforms(raw))
            assert truth.shape == (H,27) and sample['state'].shape == (1,27)
            assert len(sample['image']) == 5 and all(im.size == (224,224) for im in sample['image'])
            np.testing.assert_allclose(truth, actions[frame:frame+H], atol=1e-7, rtol=0)
            np.testing.assert_allclose(norm.unapply_actions(sample['action']), truth, atol=1e-6, rtol=0)
            smin, smax = np.array(stats['state']['min']), np.array(stats['state']['max'])
            np.testing.assert_allclose((sample['state']+1)/2*(smax-smin)+smin, raw_state, atol=1e-6, rtol=0)
            sample_id = f'assembly/episode-{episode}/frame-{frame}'
            sample_seed = int(hashlib.sha256(f'{SEED}/{sample_id}'.encode()).hexdigest()[:8],16) % (2**31)
            files = []
            for camera, im in enumerate(sample['image']):
                path = data_dir/f'ep{episode}_f{frame}_cam{camera}.png';im.save(path);files.append(identity(path))
            manifest.append({'sample_id':sample_id,'episode':episode,'task':sample['lang'],'physical_frame':int(frame),
                'valid_future_actions':H,'seed':sample_seed,'execution_phase':[start,end],
                'image_files':files,'state_sha256':hashlib.sha256(sample['state'].tobytes()).hexdigest()})
            truths.append(truth);normalized.append(sample['action']);states.append(sample['state'])
    np.savez(output/'samples.npz',truth=np.stack(truths),truth_norm=np.stack(normalized),state=np.stack(states))
    dump(output/'manifest.json',manifest)
    sources = [REPO/'scripts/assembly/quick_eval.py', REPO/'starVLA/model/framework/base_framework.py',
        REPO/'starVLA/model/framework/VLM4A/QwenPI_v3.py',
        REPO/'starVLA/model/modules/action_model/LayerwiseFM_ActionHeader.py',
        REPO/'starVLA/model/modules/vlm/lora_checkpoint.py',REPO/'starVLA/model/modules/vlm/lora_utils.py',
        REPO/'deployment/model_server/policy_wrapper.py',REPO/'deployment/model_server/policy_norm_processor.py',
        REPO/'starVLA/dataloader/gr00t_lerobot/datasets.py',REPO/'starVLA/dataloader/gr00t_lerobot/transform/state_action.py',
        REPO/'examples/assembly/train_files/data_registry/data_config.py']
    weights = {name:[identity(f) for f in p.iterdir() if f.is_file()] for name,p in CANDIDATES.items()}
    base = Path(cfg.framework.qwenvl.base_vlm)
    protocol = {'seed':SEED,'H':H,'samples_per_episode':4,'episodes':ids,'samples':len(manifest),
        'sampling':'在连续动作首次到末次变化的执行阶段均匀取4个有效锚点；变化阈值为训练半范围尺度下1e-5。',
        'primary':'sample joint normalized RMSE → episode mean → task mean → equal-task mean',
        'joint_indices':JOINTS,'joint_names':[names[i] for i in JOINTS],
        'end_effector_indices':END_EFFECTOR,'end_effector_active_indices':[i for i in END_EFFECTOR if scale[i]>0],
        'enabled_indices':FLAGS,'active_enabled_indices':ACTIVE_FLAGS,'action_names':names,
        'units':'原始字段未标注单位；JJ/XPR/XPL 的具体执行器语义未另作猜测。',
        'batch_size':1,'num_inference_timesteps':4,'dtype':'原部署 wrapper 默认：VLM/投影内部 bf16 autocast，动作头 FP32；不外加全模型 bf16 转换。',
        'tie_break':'配对 episode bootstrap 的95%区间包含0时暂按较早的27k，不宣称优胜。',
        'bootstrap':{'resamples':10000,'seed':20261126,'unit':'episode','stratified_by':'task'},
        'data_preparation_s':time.monotonic()-started,'weights':weights,'code':[identity(p) for p in sources],
        'base_model':[identity(f) for f in sorted(base.iterdir()) if f.is_file() and f.suffix in ['.safetensors','.json']],
        'metadata':[identity(f) for f in [RUN/'config.full.yaml',RUN/'config.yaml',RUN/'dataset_statistics.json',
          DATA/'train/meta/stats_gr00t.json',DATA/'val/meta/stats_gr00t.json',DATA/'val/meta/info.json',DATA/'val/meta/modality.json']],
        'cache':identity(output/'samples.npz'),'manifest_sha256':sha(output/'manifest.json')}
    protocol['fingerprint'] = fingerprint(protocol)
    protocol['total_preparation_s'] = time.monotonic()-started
    dump(output/'protocol.json',protocol)
    print('PREPARED',len(manifest),'samples',protocol['total_preparation_s'],'seconds',flush=True)


def score(pred, truth, stats):
    import numpy as np
    low, high = np.array(stats['min']), np.array(stats['max'])
    half = (high-low)/2
    active = np.flatnonzero(half>0)
    error = (pred-truth)/np.where(half>0,half,1)
    effectors = [i for i in END_EFFECTOR if half[i]>0]
    return {'joint_normalized_rmse':float(np.sqrt(np.mean(error[:,JOINTS]**2))),
      'active_normalized_rmse':float(np.sqrt(np.mean(error[:,active]**2))),
      'active_normalized_mae':float(np.mean(np.abs(error[:,active]))),
      'end_effector_active_normalized_rmse':float(np.sqrt(np.mean(error[:,effectors]**2))),
      'end_effector_active_raw_mae':float(np.mean(np.abs((pred-truth)[:,effectors]))),
      'enabled_accuracy':float(np.mean((pred[:,ACTIVE_FLAGS]>.5)==(truth[:,ACTIVE_FLAGS]>.5))),
      'constant_raw_abs_max':float(np.max(np.abs((pred-truth)[:,half==0]))),
      'per_dimension_raw_mae':np.mean(np.abs(pred-truth),axis=0).tolist()}


def gpu_snapshot():
    import subprocess
    text = subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
       '--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    processes = subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
       '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    pids = [int(x.strip()) for x in processes.splitlines() if x.strip().isdigit()]
    if any(pid != os.getpid() for pid in pids):
        raise RuntimeError(f'评估卡出现其他进程 {pids}，停止本次评估')
    return {'time':time.time(),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'memory_used_free_util':text,'pids':pids}


def evaluate(output, candidate):
    import numpy as np
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from deployment.model_server.policy_wrapper import PolicyServerWrapper
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    protocol = json.loads((output/'protocol.json').read_text())
    manifest = json.loads((output/'manifest.json').read_text())
    assert sha(output/'manifest.json') == protocol['manifest_sha256']
    assert sha(output/'samples.npz') == protocol['cache']['sha256']
    for info in protocol['weights'][candidate]+protocol['metadata']+protocol['code']:
        assert sha(info['path']) == info['sha256'], info['path']
    candidate_dir = output/candidate
    candidate_dir.mkdir(exist_ok=False)  # 不追加到其他协议或未完成的旧结果。
    cache = np.load(output/'samples.npz')
    monitor = [gpu_snapshot()]
    cfg = OmegaConf.to_container(OmegaConf.load(RUN/'config.full.yaml'),resolve=True)
    overrides = [f'{key}={json.dumps(cfg[key])}' for key in ['framework','datasets']]
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    load_start = time.monotonic()
    wrapper = PolicyServerWrapper(str(CANDIDATES[candidate]),device='cuda',use_bf16=False,config_overrides=overrides)
    model = wrapper._framework
    model.eval()
    assert not any(m.training for m in model.modules())
    assert model.action_model.num_inference_timesteps == 4
    assert wrapper.metadata['action_chunk_size'] == H
    stats = json.loads((RUN/'dataset_statistics.json').read_text())['new_embodiment']['action']
    assert model.norm_stats['new_embodiment']['action'] == stats
    torch.cuda.synchronize()
    load_s = time.monotonic()-load_start
    dump(candidate_dir/'load_validation.json',{'checkpoint':str(CANDIDATES[candidate]),'strict_native_load':True,
       'adapter_key_validation':'native validate_loaded_adapter passed','non_vlm_keys':'native load_checkpoint_weights passed',
       'saved_normalization_matches':True,'all_modules_eval':True,'metadata':wrapper.metadata,'load_seconds':load_s})
    torch.cuda.reset_peak_memory_stats()
    predictions=[];times=[];decode_s=0.0
    for index, item in enumerate(manifest):
        before = time.monotonic()
        images=[]
        for info in item['image_files']:
            assert sha(info['path']) == info['sha256']
            with Image.open(info['path']) as im:images.append(im.convert('RGB').copy())
        assert hashlib.sha256(cache['state'][index].tobytes()).hexdigest() == item['state_sha256']
        inputs = {'image':images,'state':cache['state'][index].copy(),'lang':item['task']}
        assert set(inputs) == {'image','state','lang'}  # 真实未来动作不进入模型。
        decode_s += time.monotonic()-before
        random.seed(item['seed']);np.random.seed(item['seed']);torch.manual_seed(item['seed']);torch.cuda.manual_seed_all(item['seed'])
        torch.cuda.synchronize();begin=time.monotonic()
        with torch.inference_mode():
            pred = wrapper.predict_action([inputs])['actions'][0]
        torch.cuda.synchronize();elapsed=time.monotonic()-begin
        assert pred.shape == (H,27) and np.isfinite(pred).all()
        metrics = score(pred,cache['truth'][index],stats)
        row = {'candidate':candidate,'sample_id':item['sample_id'],'episode':item['episode'],'task':item['task'],
           'frame':item['physical_frame'],'seed':item['seed'],'inference_s':elapsed,**metrics}
        assert all(math.isfinite(v) for v in metrics.values() if isinstance(v,float))
        with (candidate_dir/'samples.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        predictions.append(pred);times.append(elapsed)
        dump(candidate_dir/'progress.json',{'completed':index+1,'total':len(manifest),'last_sample':item['sample_id']})
        if index==0 or (index+1)%5==0:
            monitor.append(gpu_snapshot())
            print('EVAL_PROGRESS',candidate,index+1,'/',len(manifest),'inference_s',round(elapsed,3),flush=True)
        if index==2:
            print('ETA',candidate,'remaining_inference_s',round(float(np.median(times))*(len(manifest)-3),1),
                  'model_load_s',round(load_s,1),flush=True)
    np.savez(candidate_dir/'predictions.npz',actions=np.stack(predictions))
    dump(candidate_dir/'resources.json',{'total_s':time.monotonic()-started,'load_s':load_s,
       'inference_total_s':sum(times),'inference_mean_s':float(np.mean(times)),
       'inference_median_s':float(np.median(times)),'cache_decode_s':decode_s,'intentional_sleep_s':0,
       'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
       'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'gpu_snapshots':monitor,
       'torch':torch.__version__,'numpy':np.__version__,'cuda':torch.version.cuda})
    dump(candidate_dir/'completed.json',{'samples':len(manifest),'protocol_fingerprint':protocol['fingerprint'],
         'checkpoint':candidate,'status':'complete'})
    print('EVAL_COMPLETE',candidate,flush=True)


def report(output):
    import numpy as np
    import csv
    protocol=json.loads((output/'protocol.json').read_text())
    manifest=json.loads((output/'manifest.json').read_text())
    expected=[s['sample_id'] for s in manifest]
    all_rows={};summaries={};episodes={}
    keys=['joint_normalized_rmse','active_normalized_rmse','active_normalized_mae',
      'end_effector_active_normalized_rmse','end_effector_active_raw_mae','enabled_accuracy']
    for name in CANDIDATES:
        completed=json.loads((output/name/'completed.json').read_text())
        assert completed['protocol_fingerprint']==protocol['fingerprint'] and completed['samples']==40
        rows=[json.loads(s) for s in (output/name/'samples.jsonl').read_text().splitlines()]
        assert [s['sample_id'] for s in rows]==expected and len(set(expected))==40
        all_rows[name]=rows
        episode_rows=[]
        for ep in protocol['episodes']:
            group=[r for r in rows if r['episode']==ep];assert len(group)==4
            episode_rows.append({'episode':ep,'task':group[0]['task'],**{k:float(np.mean([r[k] for r in group])) for k in keys}})
        tasks=[]
        for task in sorted({r['task'] for r in episode_rows}):
            group=[r for r in episode_rows if r['task']==task]
            tasks.append({'task':task,**{k:float(np.mean([r[k] for r in group])) for k in keys}})
        summaries[name]={k:float(np.mean([r[k] for r in tasks])) for k in keys}
        summaries[name]['resources']=json.loads((output/name/'resources.json').read_text())
        episodes[name]=episode_rows
        dump(output/name/'by_episode.json',episode_rows);dump(output/name/'by_task.json',tasks)
    a=np.array([r['joint_normalized_rmse'] for r in episodes['step27000']])
    b=np.array([r['joint_normalized_rmse'] for r in episodes['final30000']])
    assert len({r['task'] for r in episodes['step27000']})==1
    rng=np.random.default_rng(20261126)
    indices=rng.integers(0,len(a),size=(10000,len(a)))
    draws=(b-a)[indices].mean(axis=1)
    ci=np.quantile(draws,[.025,.975]).tolist()
    recommendation='final30000' if ci[1]<0 else 'step27000'
    result={'protocol':protocol['fingerprint'],'samples_per_checkpoint':40,'seed':SEED,'H':H,
      'metrics':summaries,'primary_difference_final_minus_27k':float(np.mean(b-a)),
      'relative_change_percent':float((b.mean()/a.mean()-1)*100),'paired_episode_bootstrap_ci95':ci,
      'difference_clear':ci[0]>0 or ci[1]<0,'tentative_recommendation':recommendation,
      'limitations':['单任务10条episode、每条4帧、一个推理种子；不是跨种子稳定性保证。',
        '27k由这同一验证集的训练中指标筛选，存在选择偏差；本次仍是已有验证集内的比较，不是独立测试集。',
        '真值观测回放不模拟动作导致的环境变化；离线误差不是闭环成功率。',
        '末端通道按原字段名单列，未确认具体夹爪/执行器语义或物理单位。']}
    dump(output/'comparison.json',result)
    with (output/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['checkpoint',*keys]);writer.writeheader()
        for name,values in summaries.items():writer.writerow({'checkpoint':name,**{k:values[k] for k in keys}})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.5))
    x=np.arange(len(a));ax.plot(x,a,'o-',label='27k');ax.plot(x,b,'o-',label='Final 30k')
    ax.set_xticks(x,protocol['episodes']);ax.set_xlabel('Validation episode');ax.set_ylabel('Joint normalized RMSE (H=16)')
    ax.set_title('Paired offline evaluation: 4 anchors per episode');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    print('COMPARISON',json.dumps({k:v for k,v in result.items() if k not in ['metrics','limitations']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['prepare','evaluate','report'],required=True)
    parser.add_argument('--candidate',choices=list(CANDIDATES))
    args=parser.parse_args()
    for key,value in {'WANDB_MODE':'disabled','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
      'NO_ALBUMENTATIONS_UPDATE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2',
      'MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}.items():os.environ[key]=value
    if args.phase=='prepare':prepare(args.output)
    elif args.phase=='evaluate':
        if not args.candidate:parser.error('evaluate 需要 --candidate')
        evaluate(args.output,args.candidate)
    else:report(args.output)
