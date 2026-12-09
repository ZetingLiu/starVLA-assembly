#!/usr/bin/env python
"""Offline rollout comparison: predicted action trajectory vs ground truth.

Loads a trained StarVLA checkpoint, replays one or more full episodes from the
LeRobot dataset, and plots the policy's predicted action trajectory against the
dataset's ground-truth actions — PREDICTED IN BLUE, GROUND TRUTH IN RED.

Why this exists
---------------
The rest of the repo only evaluates inside simulators (`examples/*/eval_files/`
all spin up an env). This script needs neither a simulator nor a real robot:
it is the missing step between "training finished" and "deploy on hardware",
answering "did the policy actually learn the trajectory shape?".

IMPORTANT LIMITATION — read before interpreting the plot
--------------------------------------------------------
This is a *replay* evaluation. At every step the policy is fed the GROUND-TRUTH
observation (images and state straight from the dataset). A deployed policy
instead sees its own drifted observation, so errors compound. The result here is
therefore an OPTIMISTIC BOUND: useful for judging whether the policy learned the
motion, NOT a prediction of real-robot success rate.

Data path rationale
-------------------
This script deliberately reads samples through ``dataset[index]`` rather than
``get_step_data`` + hand-rolled preprocessing. ``LeRobotSingleDataset.__getitem__``
returns exactly what training sees, which avoids three failure modes that are
SILENT (no error, degraded output):
  1. ``example["image"]`` must be a *list* of PIL images (a bare PIL raises deep
     inside the VLM input builder).
  2. Images must be resized to the training resolution. This dataset sets neither
     ``obs_image_size`` nor ``image_size``, so training used the default 224x224
     (``gr00t_lerobot/datasets.py``), while the framework does NOT resize at
     inference time.
  3. ``state`` must be NORMALIZED. Training feeds min-max normalized state, and
     ``PolicyNormProcessor`` exposes no public forward (normalize) method.

Usage
-----
    # one episode
    python examples/piper/eval_files/offline_rollout_compare.py \
        --ckpt playground/Checkpoints/<run_id>/checkpoints/steps_15000_pytorch_model.pt \
        --episode 0

    # several episodes — the policy is loaded ONCE and reused (this is why the
    # batch path exists; looping the CLI would reload a 4B model per episode)
    python ... --ckpt <path> --num-episodes 5
    python ... --ckpt <path> --episodes 0,7,42

    # validate the data path with no checkpoint at all:
    python ... --dry-run

    # validate plotting/alignment logic (prediction := ground truth -> lines must overlap):
    python ... --self-test
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless server; no display available
import matplotlib.pyplot as plt  # noqa: E402

# Repo root: this file lives at <root>/examples/piper/eval_files/
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from omegaconf import OmegaConf  # noqa: E402

from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset  # noqa: E402
from starVLA.model.framework.share_tools import read_mode_config  # noqa: E402

# NPU support: map "cuda" -> "npu" so the CUDA-era eval path runs on Ascend.
try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except ImportError:
    pass

DEFAULT_DATA_ROOT = "playground/Datasets/PIPER_DATA"
DEFAULT_DATA_NAME = "piper_charger_300"
DEFAULT_ROBOT_TYPE = "piper_x"

# NOTE: this machine has NO CJK font installed (only DejaVu Sans), so every
# string rendered into the figure must be ASCII or it renders as tofu boxes.


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot predicted action trajectory vs ground truth for one or more episodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", type=str, default=None,
                   help="Path to steps_N_pytorch_model.pt (omit with --dry-run/--self-test)")
    p.add_argument("--episode", type=int, default=0,
                   help="Trajectory / episode index to replay (single-episode mode)")
    p.add_argument("--episodes", type=str, default=None,
                   help="Comma-separated episode list, e.g. '0,1,2,3,4'. The policy is "
                        "loaded ONCE and reused across all of them.")
    p.add_argument("--num-episodes", type=int, default=None,
                   help="Evaluate episodes 0..N-1 (mutually exclusive with --episodes)")
    p.add_argument("--stride", type=int, default=1,
                   help="1 = step-by-step closed loop (re-observe every frame, take first "
                        "action of each chunk); K = re-observe every K frames (chunked "
                        "open loop); 0 = pure open loop (single prediction at t=0)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Truncate the episode to this many steps (debugging)")
    p.add_argument("--output", type=str, default=None,
                   help="Output PNG path (default: results/offline_rollout/ep{N}_pred_vs_gt.png). "
                        "Ignored when evaluating several episodes.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Directory for multi-episode output "
                        "(default: results/offline_rollout/<run_id>)")
    p.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    p.add_argument("--data-name", type=str, default=DEFAULT_DATA_NAME)
    p.add_argument("--robot-type", type=str, default=DEFAULT_ROBOT_TYPE)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--unnorm-key", type=str, default=None,
                   help="Dataset key for un-normalization (auto-selected for single-dataset ckpts)")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate the data path only; no model, no inference")
    p.add_argument("--self-test", action="store_true",
                   help="Use ground truth as the 'prediction' — blue and red lines must overlap")
    return p.parse_args()


def resolve_episodes(args) -> list:
    """Figure out which episodes to evaluate."""
    if args.episodes:
        try:
            eps = [int(x) for x in args.episodes.split(",") if x.strip() != ""]
        except ValueError:
            raise SystemExit(f"error: --episodes must be comma-separated ints, got {args.episodes!r}")
        if not eps:
            raise SystemExit("error: --episodes was empty")
        return eps
    if args.num_episodes is not None:
        if args.num_episodes < 1:
            raise SystemExit("error: --num-episodes must be >= 1")
        return list(range(args.num_episodes))
    return [args.episode]


def load_action_names(dataset_path: Path, dim: int) -> list:
    """Prefer the names recorded in meta/info.json; fall back to generic labels."""
    try:
        info = json.loads((dataset_path / "meta" / "info.json").read_text())
        names = info["features"]["action"].get("names")
        if names:
            names = names[0] if isinstance(names[0], list) else names
            if len(names) == dim:
                return [str(n) for n in names]
    except Exception:
        pass
    base = [f"joint{i + 1}" for i in range(dim - 1)] + ["gripper"]
    return base[:dim]


def build_dataset(args):
    """Construct the single dataset using the checkpoint's OWN training config."""
    dataset_path = Path(args.data_root) / args.data_name

    # The training yaml is the SOURCE OF TRUTH for the data pipeline. The
    # checkpoint's co-located config.yaml is produced by AccessTrackedConfig,
    # which only records keys accessed through its tracked interface -- keys read
    # via plain ``dict.get(...)`` are silently dropped. ``include_state`` is read
    # that way (gr00t_lerobot/datasets.py:1420), so it is ABSENT from every saved
    # config even when training used it. Trusting the ckpt config alone would
    # build eval samples WITHOUT proprioception while the policy was trained WITH
    # it -- the exact silent-degradation trap this repo warns about.
    #
    # So: start from the yaml, then let the ckpt config override (it wins where
    # it has a value, e.g. a legitimately different data_root or batch setting).
    yaml_path = _REPO_ROOT / "examples" / "piper" / "train_files" / "starvla_piper_charger.yaml"
    data_cfg = OmegaConf.load(yaml_path).datasets.vla_data
    source = f"training yaml ({yaml_path.name})"

    if args.ckpt and Path(args.ckpt).is_file():
        model_cfg, _ = read_mode_config(args.ckpt)
        vla_cfg = model_cfg.get("datasets", {}).get("vla_data")
        if vla_cfg is None:
            raise KeyError(f"No `datasets.vla_data` in the config co-located with {args.ckpt}")
        ckpt_cfg = OmegaConf.create(vla_cfg)
        missing = [k for k in data_cfg.keys() if k not in ckpt_cfg]
        data_cfg = OmegaConf.merge(data_cfg, ckpt_cfg)
        source = f"training yaml + ckpt config overrides ({Path(args.ckpt).name})"
        if missing:
            print(f"      note: ckpt config lacked {missing}; taking those from the yaml")
    else:
        print(f"[warn] no --ckpt given; using training yaml for data config")

    data_cfg.data_root_dir = args.data_root  # honour CLI override
    print(f"      data cfg from : {source}")
    print(f"      include_state : {data_cfg.get('include_state', False)}")

    ds = make_LeRobotSingleDataset(
        data_root_dir=Path(args.data_root),
        data_name=args.data_name,
        robot_type=args.robot_type,
        delete_pause_frame=False,
        data_cfg=data_cfg,
    )
    return ds, dataset_path


def episode_global_indices(ds, episode: int, max_steps=None) -> list:
    """Map (episode, step) -> global index into the dataset.

    ``LeRobotSingleDataset.__getitem__`` does ``traj_id, base_index = self.all_steps[index]``,
    so we invert that mapping here.
    """
    idx = [i for i, (traj_id, _) in enumerate(ds.all_steps) if traj_id == episode]
    if not idx:
        available = sorted({t for t, _ in ds.all_steps})
        raise ValueError(
            f"episode {episode} not found. Available trajectory ids: "
            f"{available[:20]}{' ...' if len(available) > 20 else ''}"
        )
    if max_steps is not None:
        idx = idx[:max_steps]
    return idx


def run_inference(ds, indices, wrapper, args, dim, label=""):
    """Run the receding-horizon rollout. Returns (T, D) predictions in PHYSICAL units."""
    n_steps = len(indices)
    pred = np.full((n_steps, dim), np.nan, dtype=np.float64)
    k = 0
    n_infer = 0
    while k < n_steps:
        sample = ds[indices[k]]
        out = wrapper.predict_action([sample])
        chunk = np.asarray(out["actions"][0], dtype=np.float64)  # (H, D) physical
        n_infer += 1

        if args.stride == 0:
            take = min(len(chunk), n_steps - k)
            pred[k:k + take] = chunk[:take]
            break
        if args.stride == 1:
            pred[k] = chunk[0]
            k += 1
        else:
            take = min(args.stride, len(chunk), n_steps - k)
            pred[k:k + take] = chunk[:take]
            k += take

        if n_infer % 25 == 0 or k >= n_steps:
            print(f"      {label}step {k}/{n_steps}  ({n_infer} inferences)", flush=True)

    print(f"      {label}done: {n_infer} inferences for {n_steps} steps (stride={args.stride})")
    return pred, n_infer


def plot_episode(episode, pred, gt, mae, mse, names, dim, horizon, n_steps,
                 stride, unit_note, out_png, tag=""):
    fig, axes = plt.subplots(4, 2, figsize=(15, 13))
    axes = axes.ravel()
    t = np.arange(n_steps)

    for j in range(dim):
        ax = axes[j]
        ax.plot(t, gt[:, j], color="red", lw=2.0, label="Ground Truth")
        ax.plot(t, pred[:, j], color="blue", lw=1.6, ls="--", label="Predicted")
        ax.set_title(f"{names[j]}   (MAE={mae[j]:.5f})", fontsize=11)
        ax.set_xlabel("Timestep (one episode)")
        ax.grid(alpha=0.3)
        if j == 0:
            ax.legend(loc="best", fontsize=9)

    ax = axes[-1]
    ax.axis("off")
    summary = (
        f"{tag or '(no ckpt)'}\n"
        f"episode {episode} | {n_steps} steps | stride={stride}\n"
        f"horizon={horizon} | dims={dim}\n\n"
        f"mean MAE = {mae.mean():.5f}\n"
        f"mean MSE = {mse.mean():.6f}\n\n"
        "Blue = predicted (receding horizon)\n"
        "Red  = ground truth\n\n"
        "CAVEAT: observations are ground truth\n"
        "at every step, so errors do NOT\n"
        "compound. This is an optimistic\n"
        "bound, not a real-robot success rate."
    )
    ax.text(0.02, 0.98, summary, va="top", ha="left", fontsize=10, family="monospace")

    fig.suptitle(
        f"Offline rollout: predicted vs ground truth  "
        f"({tag + ' | ' if tag else ''}episode {episode}, stride={stride}){unit_note}",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"      figure -> {out_png}")


def ckpt_tag(ckpt_path) -> str:
    """Filesystem-safe identity of a checkpoint, e.g. ``step10000``.

    A sweep compares checkpoints of the SAME run, so the step number has to be
    part of every output path -- otherwise ``ep{N}_*.png`` written for steps
    5000 and 10000 land in one directory and silently overwrite each other.
    Falls back to the run directory name for checkpoints whose filename carries
    no step number.
    """
    if not ckpt_path:
        return ""
    m = re.search(r"steps?_(\d+)", Path(ckpt_path).stem)
    if m:
        return f"step{int(m.group(1))}"          # steps_05000 -> step5000
    return Path(ckpt_path).parent.parent.name


def main() -> int:
    args = parse_args()
    episodes = resolve_episodes(args)
    multi = len(episodes) > 1

    print(f"[1/4] Loading dataset: {args.data_root}/{args.data_name}")
    ds, dataset_path = build_dataset(args)

    # --- probe one sample so we fail loudly HERE rather than mid-rollout -------
    probe_ep = episodes[0]
    probe_idx = episode_global_indices(ds, probe_ep, args.max_steps)
    probe = ds[probe_idx[0]]
    images = probe["image"]
    if not isinstance(images, list):
        raise TypeError(f"expected `image` to be a list, got {type(images).__name__}")
    print(f"      sample keys   : {sorted(probe.keys())}")
    print(f"      image         : list[{len(images)}] of {type(images[0]).__name__}, "
          f"size={images[0].size}")
    action_arr = np.asarray(probe["action"])
    # `state` is OPTIONAL (only present when the training config set
    # include_state: true). It must match training exactly -- a mismatch makes
    # embodied policies degrade SILENTLY, so we surface it loudly rather than
    # dying on a KeyError.
    if "state" in probe:
        state_arr = np.asarray(probe["state"])
        print(f"      state         : {state_arr.shape} {state_arr.dtype}")
    else:
        print("      state         : ABSENT")
        print("      ⚠️  this checkpoint's config has no include_state, so samples carry no")
        print("          proprioception. If training DID feed state, this run will silently")
        print("          degrade. Verify against the training config before trusting the plot.")
    print(f"      action chunk  : {action_arr.shape} {action_arr.dtype}")
    print(f"      lang          : {str(probe['lang'])[:70]!r}")

    dim = action_arr.shape[-1]
    horizon = action_arr.shape[0]
    names = load_action_names(dataset_path, dim)
    print(f"      action dims   : {dim} -> {names}")
    print(f"      episodes      : {episodes}")

    if args.dry_run:
        print("\n[dry-run] data path OK; no inference performed. Sample GT chunk:")
        for j in range(dim):
            print(f"    {names[j]:<26} {action_arr[0, j]: .5f}")
        return 0

    # --- load the policy ONCE (this is the whole point of the batch path) ------
    from deployment.model_server.policy_wrapper import PolicyServerWrapper

    if args.self_test:
        print("[2/4] SELF-TEST: prediction := ground truth (lines must overlap)")
        wrapper = None
        unit_note = " (normalized units — self-test)"
    else:
        if not args.ckpt:
            print("error: --ckpt is required unless --dry-run/--self-test", file=sys.stderr)
            return 2
        print(f"[2/4] Loading checkpoint ONCE and reusing for {len(episodes)} episode(s): {args.ckpt}")
        wrapper = PolicyServerWrapper(args.ckpt, device=args.device, unnorm_key=args.unnorm_key)
        print(f"      unnorm_key    : {wrapper._default_unnorm_key}")
        unit_note = ""

    # One directory per (run, checkpoint). Comparing checkpoints of the SAME run
    # is the whole point of a sweep, so the step MUST be in the path -- without
    # it, ep{N}_*.png from steps 5000 and 10000 land in one directory and
    # silently overwrite each other.
    tag = ckpt_tag(args.ckpt)
    if args.output_dir:
        out_dir = Path(args.output_dir)
    elif args.ckpt:
        out_dir = (_REPO_ROOT / "results" / "offline_rollout"
                   / Path(args.ckpt).parent.parent.name / tag)
    else:
        out_dir = _REPO_ROOT / "results" / "offline_rollout" / "selftest"

    # --- evaluate each episode -------------------------------------------------
    print(f"[3/4] Evaluating {len(episodes)} episode(s)")
    results = []
    for ep in episodes:
        try:
            indices = episode_global_indices(ds, ep, args.max_steps)
        except ValueError as exc:
            print(f"  [ep {ep}] SKIPPED: {exc}")
            results.append({"episode": ep, "ok": False, "reason": str(exc)})
            continue

        n_steps = len(indices)
        print(f"\n  --- episode {ep}: {n_steps} steps ---")
        gt_norm = np.stack([np.asarray(ds[i]["action"])[0] for i in indices])  # (L, D)

        if args.self_test:
            pred = gt_norm.astype(np.float64)
            gt = gt_norm.astype(np.float64)
            n_infer = 0
        else:
            pred, n_infer = run_inference(ds, indices, wrapper, args, dim, label=f"[ep {ep}] ")
            # wrapper.predict_action already un-normalizes, so `pred` is physical.
            # GT came from the dataset normalized -> unapply via the SAME transforms.
            proc = wrapper.get_norm_processor()
            gt = np.asarray(proc.unapply_actions(gt_norm.astype(np.float32)), dtype=np.float64)

        valid = ~np.isnan(pred).any(axis=1)
        err = pred[valid] - gt[valid]
        mae = np.abs(err).mean(axis=0)
        mse = (err ** 2).mean(axis=0)

        # per-episode report
        lines = [f"ckpt={args.ckpt or '<self-test>'}",
                 f"episode={ep}  steps={n_steps}  valid={int(valid.sum())}  "
                 f"stride={args.stride}  horizon={horizon}", ""]
        lines.append(f"{'dim':<26}{'MAE':>12}{'MSE':>14}{'GT range':>22}")
        lines.append("-" * 74)
        for j in range(dim):
            rng = f"[{gt[:, j].min():.4f}, {gt[:, j].max():.4f}]"
            lines.append(f"{names[j]:<26}{mae[j]:>12.5f}{mse[j]:>14.6f}{rng:>22}")
        lines.append("-" * 74)
        lines.append(f"{'OVERALL':<26}{mae.mean():>12.5f}{mse.mean():>14.6f}")
        report = "\n".join(lines)
        print("\n" + report)

        out_png = Path(args.output) if (args.output and not multi) else (
            out_dir / f"ep{ep}_pred_vs_gt.png"
        )
        plot_episode(ep, pred, gt, mae, mse, names, dim, horizon, n_steps,
                     args.stride, unit_note, out_png, tag=tag)
        out_png.with_suffix(".txt").write_text(report + "\n")
        np.savez(out_png.with_suffix(".npz"), predicted=pred, ground_truth=gt,
                 names=np.array(names))
        print(f"      metrics -> {out_png.with_suffix('.txt')}")
        print(f"      arrays  -> {out_png.with_suffix('.npz')}")

        results.append({"episode": ep, "ok": True, "steps": n_steps,
                        "n_infer": n_infer, "mae": mae, "mse": mse})

    # --- aggregate summary -----------------------------------------------------
    ok = [r for r in results if r["ok"]]
    print(f"\n[4/4] Summary  ({len(ok)}/{len(results)} episodes evaluated)")
    if ok:
        all_mae = np.stack([r["mae"] for r in ok])   # (n_ep, D)
        print(f"\n{'episode':>8}{'steps':>8}{'infer':>8}{'mean MAE':>12}{'mean MSE':>13}")
        print("-" * 51)
        for r in ok:
            print(f"{r['episode']:>8}{r['steps']:>8}{r['n_infer']:>8}"
                  f"{r['mae'].mean():>12.5f}{r['mse'].mean():>13.6f}")
        print("-" * 51)
        print(f"{'ALL':>8}{'':>8}{'':>8}{all_mae.mean():>12.5f}")
        print(f"\nper-dim MAE averaged over {len(ok)} episode(s):")
        for j in range(dim):
            print(f"  {names[j]:<26}{all_mae[:, j].mean():>12.5f}"
                  f"  (+-{all_mae[:, j].std():.5f})")

        summary_path = out_dir / "summary.txt"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "a") as f:
            f.write(f"# ckpt={args.ckpt} stride={args.stride} episodes={[r['episode'] for r in ok]}\n")
            for j in range(dim):
                f.write(f"{names[j]}\t{all_mae[:, j].mean():.6f}\n")
            f.write(f"OVERALL\t{all_mae.mean():.6f}\n\n")
        print(f"\nappended -> {summary_path}")
        print(f"figures  -> {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
