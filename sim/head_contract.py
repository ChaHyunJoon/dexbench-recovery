"""Write DexBench's GR00T client contract for the head-camera checkpoint (chahj/groot-dexbench-head).

Run with the simulator's Python, which has DexBench's joint and camera tables:

    /isaac-sim/python.sh sim/head_contract.py <out_dir> <checkpoint_dir>

DexBench's own generator (dexbench_arena_gr00t.policy.wuji2_gr00t_config) writes the contract of its GA checkpoint:
groups left_arm/right_arm/head/hands/torso, horizon 40, 320x180 frames. Ours was trained on the dataset's recorded
layout (DexBench's ``wuji2_rrc_v1``: torso, right arm, right hand, left arm, left hand, neck), horizon 32, the two
head cameras at the dataset's 640x360. Everything else is DexBench's: the same joint names, action and state
tables, and camera observations. The checkpoint's processor config is checked against all of that before
anything is written, and its own modality file (training/dexbench_config.py) is the one the client registers.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import yaml

from dexbench_arena.embodiments.rby1_wuji2.camera_contract import EGO_CAMERAS
from dexbench_arena.embodiments.rby1_wuji2.constants import RBY1_WUJI2_JOINT_ACTION_NAMES, RBY1_WUJI2_WHEEL_JOINT_NAMES
from dexbench_arena.embodiments.rby1_wuji2.joint_groups import WUJI2_RECORDED_JOINT_GROUPS

HORIZON = 32          # the checkpoint's action horizon (training/dexbench_config.py, ACTION_HORIZON default)
CHUNK = 16            # steps executed per chunk: DexBench's EXECUTION_HORIZON, and what Manifold runs
IMAGE = [360, 640, 3]  # the dataset's video size; DexBench renders the head cameras at 640x360


def main(out: Path, ckpt: Path) -> Path:
    proc = json.loads((ckpt / "processor_config.json").read_text())
    served = proc["processor_kwargs"]["modality_configs"]["new_embodiment"]
    groups = {k: list(v) for k, v in WUJI2_RECORDED_JOINT_GROUPS.items()}
    problems = []
    if list(served["video"]["modality_keys"]) != list(EGO_CAMERAS):
        problems.append(f"video keys {served['video']['modality_keys']} != {list(EGO_CAMERAS)}")
    for key in ("state", "action"):
        if sorted(served[key]["modality_keys"]) != sorted(groups):
            problems.append(f"{key} keys {served[key]['modality_keys']} != {list(groups)}")
    if list(served["action"]["delta_indices"]) != list(range(HORIZON)):
        problems.append(f"action delta_indices has {len(served['action']['delta_indices'])} steps, expected {HORIZON}")
    if problems:
        sys.exit("head_contract: the checkpoint does not match this contract: " + "; ".join(problems))

    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    modality = out / "head_modality.py"
    shutil.copyfile(ckpt / "training" / "dexbench_config.py", modality)
    action_names = list(RBY1_WUJI2_JOINT_ACTION_NAMES)
    state_names = action_names + list(RBY1_WUJI2_WHEEL_JOINT_NAMES)
    if sorted(n for g in groups.values() for n in g) != sorted(action_names):
        sys.exit("head_contract: the recorded groups do not name every action joint exactly once")
    docs = {
        "policy_joints.yaml": {"joints": groups},
        "action_joints.yaml": {"joints": {n: i for i, n in enumerate(action_names)}},
        "state_joints.yaml": {"joints": {n: i for i, n in enumerate(state_names)}},
        "policy.yaml": {
            "embodiment_tag": "NEW_EMBODIMENT",
            "action_horizon": HORIZON,
            "action_chunk_length": CHUNK,
            "target_image_size": IMAGE,
            "pov_cam_name_sim": list(EGO_CAMERAS.values()),
            "modality_config_path": str(modality),
            "policy_joints_config_path": str(out / "policy_joints.yaml"),
            "action_joints_config_path": str(out / "action_joints.yaml"),
            "state_joints_config_path": str(out / "state_joints.yaml"),
        },
    }
    for name, doc in docs.items():
        (out / name).write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"head_contract: wrote {out}/policy.yaml (groups {list(groups)}, horizon {HORIZON}, chunk {CHUNK}, "
          f"image {IMAGE[1]}x{IMAGE[0]}, cameras {list(EGO_CAMERAS.values())})")
    return out / "policy.yaml"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
