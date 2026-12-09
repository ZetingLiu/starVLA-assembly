"""从专家录像复查吸盘切换时机。默认使用验证 EP8，分别评价切换帧和相邻未切换帧。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import torch
from omegaconf import OmegaConf

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from starVLA.assembly_state import switch_events
from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset


def evaluate(checkpoint, split, episodes, seed, reference=None):
    # H50 的完整权重和训练配置由同一轮训练输出，避免评另一轮的统计值。
    run = checkpoint.resolve().parents[1]
    cfg = OmegaConf.load(run / 'config.full.yaml')
    data_cfg = cfg.datasets.vla_data
    protocol = data_cfg.get('assembly_state_protocol', 'legacy_v1')
    if protocol not in ('legacy_v1', 'causal_v2'):
        raise ValueError(f'不支持的装盒状态协议 {protocol}')
    jj_mode = 'neutral' if protocol == 'causal_v2' else 'raw'
    median = None
    if reference is not None:
        ref = json.loads(reference.read_text())
        expected_hash = hashlib.sha256((run / 'dataset_statistics.json').read_bytes()).hexdigest()
        if protocol != 'legacy_v1' or ref['statistics_sha256'] != expected_hash:
            raise ValueError('JJ 参考值不适用于此权重协议或归一化统计')
        median = np.asarray(ref['median_m'], dtype=np.float32)
        if (ref['channels'] != ['JJ_L1','JJ_L2','JJ_R1','JJ_R2'] or median.shape != (4,)
                or not np.isfinite(median).all()):
            raise ValueError('JJ 参考文件的字段或数值无效')
        jj_mode = 'train-median'
    root = Path(data_cfg.data_root_dir)
    ds = make_LeRobotSingleDataset(root, split, 'assembly_joints27', data_cfg=data_cfg, action_horizon=50)
    ds.transforms.eval()
    full = OmegaConf.to_container(cfg, resolve=True)
    overrides = [k + '=' + json.dumps(full[k]) for k in ('framework', 'datasets')]
    model = PolicyServerWrapper(str(checkpoint), device='cuda', config_overrides=overrides)
    if model.metadata['action_chunk_size'] != 50:
        raise ValueError('此评测使用 H50 权重')
    reports = [evaluate_episode(root, ds, model, protocol, split, episode, seed, median) for episode in episodes]
    summary = {}
    all_rows = [row for report in reports for row in report['rows']]
    for mode in sorted({row['input_mode'] for row in all_rows}):
        summary[mode] = {}
        for offset, label in ((-1, 'before'), (0, 'at_switch'), (1, 'after')):
            matches = [row['correct'] for row in all_rows if row['input_mode'] == mode and row['offset'] == offset]
            summary[mode][label] = {'correct': sum(matches), 'total': len(matches)}
    return dict(checkpoint=str(checkpoint), protocol=protocol, split=split, seed=seed,
                jj_mode=jj_mode, summary=summary, episodes=reports)


def evaluate_episode(root, ds, model, protocol, split, episode, seed, median):
    table = pads.dataset(str(root / split / 'data'), format='parquet').to_table(
        filter=pads.field('episode_index') == episode, columns=['frame_index', 'action']).sort_by('frame_index')
    if not len(table) or table['frame_index'].to_pylist() != list(range(len(table))):
        raise ValueError(f'{split} 中找不到连续的 EP{episode}')
    names = json.loads((root / split / 'meta/info.json').read_text())['features']['action']['names']
    switches = [i for i, name in enumerate(names) if name.endswith('.enabled')]
    actions = np.array(table['action'].to_pylist(), dtype=np.float32)
    transitions = list(switch_events(actions, switches))
    if not len(transitions):
        raise ValueError('本条轨迹没有可评价的开关切换')
    rows = []
    # 每个锚点只评分第一个动作。其余观测来自专家录像，因此此处不报告物理成功率。
    for event, channels in transitions:
        for t in range(max(0, event - 1), min(len(actions), event + 2)):
            raw = ds.get_step_data(episode, t)
            previous = actions[t - 1, switches] if t else np.zeros(len(switches), dtype=np.float32)
            modes = ('previous', 'recorded') if protocol == 'legacy_v1' else ('previous',)
            for mode in modes:
                sample_data = dict(raw)
                state = np.asarray(raw['state.joints27']).copy()
                if median is not None:
                    state[0, 12:16] = median
                if mode == 'previous':
                    state[0, switches] = previous
                sample_data['state.joints27'] = state
                sample = ds._pack_sample(ds.transforms(sample_data))
                inputs = {k: sample[k] for k in ('image', 'state', 'lang')}
                inputs['state'] = np.clip(inputs['state'], -1, 1)
                noise_seed = int.from_bytes(hashlib.sha256(f'{seed}:{episode}:{t}'.encode()).digest()[:8], 'big')
                torch.cuda.manual_seed(noise_seed)
                with torch.inference_mode():
                    output = model.predict_action([inputs])['actions'][0]
                if output.shape != (50,27) or not np.isfinite(output).all():
                    raise ValueError('模型动作形状或数值无效')
                for index in channels:
                    rows.append(dict(frame=t, offset=int(t-event), channel=names[index], input_mode=mode,
                                     target=float(actions[t,index]), output=float(output[0,index]),
                                     correct=bool((output[0,index] > .5) == (actions[t,index] > .5))))
    return dict(episode=episode, transitions=len(transitions), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--split', choices=('train','val'), default='val')
    parser.add_argument('--episode', type=int, nargs='+', default=[8], help='一个或多个原始 episode 编号')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--jj-reference', type=Path, help='旧权重使用部署的 jj_reference.json 对照 train-median；省略时使用实时读数')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'结果文件已存在 {args.out}')
    if len(args.episode) != len(set(args.episode)):
        parser.error('episode 编号重复')
    result = evaluate(args.checkpoint, args.split, args.episode, args.seed, args.jj_reference)
    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
