"""Turn one task folder of RLWRLD/DexBench-datasets (LeRobot v3.0) into a GR00T training set.

    python train/prepare_data.py SRC DST --converter convert_lerobot_v30_to_v21.py [--holdout-every 20]

1. Converts SRC to LeRobot v2.1 with the dataset's own lossless converter
   (tools/convert_lerobot_v30_to_v21.py at the pinned dataset revision), keeping only
   the head-camera videos: the converter is pointed at a view of SRC whose info.json
   lists only camera_ego_left/right, so the wrist videos need not be downloaded.
2. Writes meta/modality.json (the v3.0 folders have none): the layout the CSI-Dex
   checkpoint was trained with, minus the wrist cameras.
3. Holds out every N-th episode (episode_index % N == N-1): they are dropped from
   meta/episodes.jsonl, which is the list GR00T's loader trains on, and listed in
   meta/holdout.json for tools/openloop.py --holdout-every N. Nothing is renumbered.

meta/stats.json is left to GR00T (gr00t/data/stats.py runs at the start of training).
Needs: av, numpy, pandas, pyarrow.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HEAD = ["observation.images.camera_ego_left", "observation.images.camera_ego_right"]
GROUPS = {  # 66-D joint_position / action slices (dataset order), as in CSI-Dex dataset_meta/modality.json
    "wheel_joints": (0, 4),
    "torso_joints": (4, 10),
    "right_arm_joints": (10, 17),
    "right_hand_joints": (17, 37),
    "left_arm_joints": (37, 44),
    "left_hand_joints": (44, 64),
    "neck_joints": (64, 66),
}


def modality_json() -> dict:
    return {
        "state": {k: {"start": s, "end": e, "original_key": "observation.joint_position"} for k, (s, e) in GROUPS.items()},
        "action": {k: {"start": s, "end": e} for k, (s, e) in GROUPS.items()},
        "video": {k.split(".")[-1]: {"original_key": k} for k in HEAD},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def head_only_view(src: Path, view: Path) -> None:
    """SRC with the wrist video features removed from info.json; data and videos are symlinks."""
    info = json.loads((src / "meta/info.json").read_text())
    missing = [k for k in HEAD if k not in info["features"]]
    if missing:
        sys.exit(f"{src}: no {missing} in info.json")
    info["features"] = {k: v for k, v in info["features"].items() if v.get("dtype") != "video" or k in HEAD}
    if view.exists():
        shutil.rmtree(view)
    (view / "meta").mkdir(parents=True)
    for p in (src / "meta").iterdir():
        if p.name != "info.json":
            (view / "meta" / p.name).symlink_to(p.resolve(), target_is_directory=p.is_dir())
    (view / "meta/info.json").write_text(json.dumps(info, indent=4))
    for d in ("data", "videos"):
        (view / d).symlink_to((src / d).resolve(), target_is_directory=True)


def hold_out(dst: Path, every: int) -> list[int]:
    meta = dst / "meta"
    eps = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines() if line.strip()]
    held = [e for e in eps if e["episode_index"] % every == every - 1]
    keep = [e for e in eps if e["episode_index"] % every != every - 1]
    (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in keep))
    stats = meta / "episodes_stats.jsonl"
    if stats.is_file():
        held_ids = {e["episode_index"] for e in held}
        lines = [line for line in stats.read_text().splitlines() if line.strip()]
        stats.write_text("".join(line + "\n" for line in lines if json.loads(line)["episode_index"] not in held_ids))
    info = json.loads((meta / "info.json").read_text())
    info["total_episodes"] = len(keep)
    info["total_frames"] = int(sum(e["length"] for e in keep))
    info["splits"] = {"train": f"0:{len(keep)}"}
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    (meta / "holdout.json").write_text(json.dumps({
        "rule": f"episode_index % {every} == {every - 1}",
        "episodes": [e["episode_index"] for e in held],
        "frames": int(sum(e["length"] for e in held)),
    }, indent=2))
    return [e["episode_index"] for e in held]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--converter", type=Path, required=True)
    ap.add_argument("--holdout-every", type=int, default=20, help="0 = keep every episode")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()

    view = a.dst.with_name(a.dst.name + ".view")
    head_only_view(a.src, view)
    subprocess.run([sys.executable, str(a.converter), str(view), str(a.dst), "--jobs", str(a.jobs)], check=True)
    shutil.rmtree(view)
    (a.dst / "meta/modality.json").write_text(json.dumps(modality_json(), indent=4))
    held = hold_out(a.dst, a.holdout_every) if a.holdout_every > 0 else []
    info = json.loads((a.dst / "meta/info.json").read_text())
    print(f"PREPARED {a.dst}: {info['total_episodes']} training episodes, {info['total_frames']} frames; "
          f"held out {len(held)}: {held}", flush=True)


if __name__ == "__main__":
    main()
