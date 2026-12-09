"""Create a lightweight StarVLA view without modifying the LeRobot source.

This prepares metadata only. It does not launch training or convert videos.
Existing view entries must match their expected targets/content.
"""

import argparse
import json
from pathlib import Path


def link_checked(target: Path, link: Path):
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise FileExistsError(f"Unexpected link target: {link}")
    elif link.exists():
        raise FileExistsError(f"Refusing to overwrite {link}")
    else:
        link.symlink_to(target, target_is_directory=target.is_dir())


def prepare(source: Path, view: Path):
    source = source.resolve(strict=True)
    if view.resolve() == source:
        raise ValueError("The view must not be the source dataset")
    info = json.loads((source / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    for name in ("action", "observation.state"):
        assert info["features"][name]["shape"] == [7], name
    for camera in ("main", "wrist"):
        assert f"observation.images.{camera}" in info["features"]

    (view / "meta").mkdir(parents=True, exist_ok=True)
    for name in ("data", "videos", "meta/info.json", "meta/tasks.parquet", "meta/episodes"):
        link_checked(source / name, view / name)

    modality = {
        "state": {
            "joint_positions": {"start": 0, "end": 6, "original_key": "observation.state", "absolute": True},
            "gripper_position": {"start": 6, "end": 7, "original_key": "observation.state", "absolute": True},
        },
        "action": {
            "joint_positions": {"start": 0, "end": 6, "original_key": "action", "absolute": True},
            "gripper_position": {"start": 6, "end": 7, "original_key": "action", "absolute": True},
        },
        "video": {
            "main": {"original_key": "observation.images.main"},
            "wrist": {"original_key": "observation.images.wrist"},
        },
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }
    path = view / "meta/modality.json"
    if path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite a metadata link: {path}")
    if path.exists():
        if json.loads(path.read_text()) != modality:
            raise FileExistsError(f"Different modality metadata already exists: {path}")
    else:
        path.write_text(json.dumps(modality, indent=2) + "\n")
    print(json.dumps({"source": str(source), "view": str(view),
                      "frames": info["total_frames"], "episodes": info["total_episodes"],
                      "fps": info["fps"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/home/hello/vla/piper/data/lerobot_v3/rawdata_1027"))
    parser.add_argument("--view", type=Path, default=Path("/home/hello/vla/piper/data/starvla/rawdata_1027"))
    args = parser.parse_args()
    prepare(args.source, args.view)
