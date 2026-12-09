"""Full recorded-observation replay, non-overlapping 16-action chunks."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/assembly-full-episode-mpl')
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
from quick_eval import RUN, DATA, CANDIDATES, H, SEED, dump, identity, score, gpu_snapshot

EPISODES = [8, 9, 19, 41]


def plot(output, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dims = [v for pair in zip(range(6), range(6, 12)) for v in pair] + [21, 24, 17, 19]
    for ep in EPISODES:
        data = np.load(output / f'episode_{ep:02d}.npz')
        t, pred, gt = data['time_s'], data['pred'], data['gt']
        fig, axes = plt.subplots(8, 2, figsize=(16, 19), sharex=True)
        for ax, dim in zip(axes.flat, dims):
            ax.plot(t, gt[:, dim], color='#ee9850', lw=1.9, label='GT', alpha=.9)
            ax.plot(t, pred[:, dim], color='#168bb9', lw=1.1, ls='--', label='Pred')
            ax.set_title(names[dim], loc='left', fontsize=11, fontweight='bold', color='#334d5c')
            ax.set_xlim(t[0], t[-1])
            ax.grid(alpha=.18)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=9, labelbottom=True)
            ax.set_xlabel('Time (s)', fontsize=9)
        fig.suptitle(f'Episode {ep:02d} | complete Pred vs GT | checkpoint 27k', fontsize=21, y=.995)
        fig.text(.5, .974, f'{len(t):,} frames | 0.00–{t[-1]:.2f} s | 30 Hz | re-observe every 16 frames | all frames covered', ha='center', fontsize=12)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .966), ncol=2, frameon=False)
        fig.text(.5, .008, 'Original action values (units not specified). 16 varying channels shown; 11 constant channels omitted. Offline recorded observations.', ha='center', fontsize=10, color='#546674')
        fig.tight_layout(rect=[0, .02, 1, .947], h_pad=1.1)
        fig.savefig(output / f'episode_{ep:02d}_full_pred_vs_gt.png', dpi=150, facecolor='white')
        plt.close(fig)


def run(output):
    import torch
    import pyarrow.dataset as pads
    from omegaconf import OmegaConf
    from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset
    from deployment.model_server.policy_wrapper import PolicyServerWrapper
    from deployment.model_server.policy_norm_processor import PolicyNormProcessor
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    monitor = [gpu_snapshot()]
    cfg = OmegaConf.load(RUN / 'config.full.yaml')
    cfg.datasets.vla_data.data_mix = 'assembly_val'
    ds = make_LeRobotSingleDataset(DATA, 'val', 'assembly_joints27', data_cfg=cfg.datasets.vla_data)
    ds.transforms.eval()
    table = pads.dataset(str(DATA / 'val/data'), format='parquet').to_table(
        columns=['episode_index', 'frame_index', 'timestamp', 'action'],
        filter=pads.field('episode_index').isin(EPISODES)).to_pandas()
    names = json.loads((DATA / 'val/meta/info.json').read_text())['features']['action']['names']
    saved_stats = json.loads((RUN / 'dataset_statistics.json').read_text())['new_embodiment']
    stats = saved_stats['action']
    norm = PolicyNormProcessor(str(CANDIDATES['step27000']))
    manifest = []
    for ep in EPISODES:
        n = len(table[table.episode_index == ep])
        for frame in range(0, n, H):
            sample_id = f'assembly/episode-{ep}/frame-{frame}'
            seed = int(hashlib.sha256(f'{SEED}/{sample_id}'.encode()).hexdigest()[:8], 16) % (2**31)
            manifest.append(dict(episode=ep, frame=frame, valid=min(H, n-frame), seed=seed, sample_id=sample_id))
    dump(output / 'manifest.json', manifest)
    dump(output / 'protocol.json', dict(episodes=EPISODES, H=H, stride=H, seed=SEED, fps=30,
        checkpoint=str(CANDIDATES['step27000']), action_names=names,
        mode='Offline recorded observations at every anchor. Predict 16, concatenate without interpolation; clip final chunk to true episode length.',
        input_keys=['image', 'state', 'lang'],
        weights=[identity(p) for p in CANDIDATES['step27000'].iterdir() if p.is_file()],
        config=identity(RUN / 'config.full.yaml'), normalization=identity(RUN / 'dataset_statistics.json'),
        data_files=[identity(p) for p in sorted((DATA / 'val/data').glob('**/*.parquet'))],
        source=identity(__file__)))
    full_cfg = OmegaConf.to_container(OmegaConf.load(RUN / 'config.full.yaml'), resolve=True)
    overrides = [f'{key}={json.dumps(full_cfg[key])}' for key in ['framework', 'datasets']]
    monitor.append(gpu_snapshot())
    load_start = time.monotonic()
    wrapper = PolicyServerWrapper(str(CANDIDATES['step27000']), device='cuda', use_bf16=False, config_overrides=overrides)
    model = wrapper._framework
    model.eval()
    assert not any(m.training for m in model.modules())
    assert model.action_model.num_inference_timesteps == 4
    assert wrapper.metadata['action_chunk_size'] == H
    assert model.norm_stats['new_embodiment']['action'] == stats
    torch.cuda.synchronize()
    load_s = time.monotonic() - load_start
    dump(output / 'load_validation.json', dict(strict_native_load=True, all_modules_eval=True,
        saved_normalization_matches=True, metadata=wrapper.metadata, load_seconds=load_s))
    torch.cuda.reset_peak_memory_stats()
    done, decode_s, infer_s = 0, 0., 0.
    summaries = []
    for ep in EPISODES:
        ep_start = time.monotonic()
        rows = table[table.episode_index == ep].sort_values('frame_index')
        frames = rows.frame_index.to_numpy()
        gt = np.stack(rows.action.to_numpy())
        n = len(gt)
        assert np.array_equal(frames, np.arange(n))
        assert n == int(ds.trajectory_lengths[ds.get_trajectory_index(ep)])
        np.testing.assert_allclose(rows.timestamp.to_numpy(), frames / 30, atol=1e-5, rtol=0)
        pred = np.full((n, 27), np.nan, dtype=np.float32)
        coverage = np.zeros(n, dtype=np.int32)
        for item in [m for m in manifest if m['episode'] == ep]:
            frame, valid, seed = item['frame'], item['valid'], item['seed']
            begin = time.monotonic()
            raw = ds.get_step_data(ep, frame)
            np.testing.assert_allclose(raw['action.joints27'][:valid], gt[frame:frame+valid], atol=1e-7, rtol=0)
            sample = ds._pack_sample(ds.transforms(raw))
            np.testing.assert_allclose(norm.unapply_actions(sample['action'])[:valid], gt[frame:frame+valid], atol=1e-6, rtol=0)
            assert len(sample['image']) == 5 and all(im.size == (224, 224) for im in sample['image'])
            assert sample['state'].shape == (1, 27)
            inputs = {key: sample[key] for key in ['image', 'state', 'lang']}
            decode_s += time.monotonic() - begin
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
            begin = time.monotonic()
            with torch.inference_mode():
                chunk = wrapper.predict_action([inputs])['actions'][0]
            torch.cuda.synchronize()
            elapsed = time.monotonic() - begin
            infer_s += elapsed
            assert chunk.shape == (H, 27) and np.isfinite(chunk).all()
            pred[frame:frame+valid] = chunk[:valid]
            coverage[frame:frame+valid] += 1
            done += 1
            with (output / 'chunks.jsonl').open('a') as f:
                f.write(json.dumps(dict(**item, inference_s=elapsed,
                    state_sha256=hashlib.sha256(inputs['state'].tobytes()).hexdigest(),
                    image_sha256=[hashlib.sha256(im.tobytes()).hexdigest() for im in inputs['image']],
                    **score(chunk[:valid], gt[frame:frame+valid], stats))) + '\n')
            dump(output / 'progress.json', dict(completed_chunks=done, total_chunks=len(manifest), episode=ep,
                frames_complete=frame+valid, episode_frames=n, elapsed_s=time.monotonic()-start))
            if done == 1 or done % 20 == 0:
                monitor.append(gpu_snapshot())
                print('PROGRESS', done, '/', len(manifest), 'episode', ep, 'frames', frame+valid, '/', n,
                      'elapsed_s', round(time.monotonic()-start, 1), flush=True)
        assert (coverage == 1).all() and np.isfinite(pred).all()
        np.savez_compressed(output / f'episode_{ep:02d}.npz', frame=frames, time_s=frames/30,
                            pred=pred, gt=gt, coverage=coverage, anchors=np.arange(0, n, H))
        summaries.append(dict(episode=ep, frames=n, chunks=(n+H-1)//H, last_frame=int(frames[-1]),
            last_timestamp_s=float(frames[-1]/30), duration_s=n/30, coverage_min=int(coverage.min()),
            coverage_max=int(coverage.max()), elapsed_s=time.monotonic()-ep_start, **score(pred, gt, stats)))
        dump(output / 'episodes.json', summaries)
        print('EPISODE_COMPLETE', ep, n, flush=True)
    assert done == len(manifest)
    dump(output / 'resources.json', dict(total_s=time.monotonic()-start, load_s=load_s,
        inference_s=infer_s, decode_s=decode_s, gpu_snapshots=monitor,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    plot(output, names)
    dump(output / 'completed.json', dict(status='complete', episodes=EPISODES, chunks=done,
        frames=sum(s['frames'] for s in summaries), every_frame_predicted_exactly_once=True,
        elapsed_s=time.monotonic()-start))
    print('ALL_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
