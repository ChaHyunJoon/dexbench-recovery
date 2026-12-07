"""Joint names of the 62-joint DexBench vector, and the GR00T state/action groups.

Manifold's `rby1_wuji2_joint_absolute` vector (what `obs.state["joint_pos"]` holds
and what an action row must hold) uses the layout RLWRLD documents for DexBench
(RLWRLD/DexBench-Isaac-GR00T, examples/DexBench/README.md):

    0:7    left_arm_0 .. left_arm_6
    7:14   right_arm_0 .. right_arm_6
    14:16  head_0, head_1
    16:56  hands, stage-major: for each of the 4 joint stages, the 5 left-hand
           joints (thumb, index, middle, ring, pinky), then the 5 right-hand ones
    56:62  torso_0 .. torso_5

A GR00T checkpoint names its own state/action groups. The groups below cover both
known DexBench layouts:

- RLWRLD's config: left_arm_joints, right_arm_joints, head_joints, hands_joints,
  torso_joints (already the Manifold order).
- The raw dataset order used by CSI-Dex/groot-n17-dexbench-multitask:
  torso_joints, right_arm_joints, right_hand_joints, left_arm_joints,
  left_hand_joints, neck_joints (names from the dataset's meta/info.json).

Mapping by joint name, not by slice, means one table serves every checkpoint and a
wrong guess fails loudly at startup instead of scrambling joints silently.
"""

from __future__ import annotations

import numpy as np

FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
THUMB_STAGES = ("cmc_flex", "cmc_abd", "mcp", "ip")
FINGER_STAGES = ("mcp_flex", "mcp_abd", "pip", "dip")


def _hand_joint(side: str, finger: str, stage: int) -> str:
    stages = THUMB_STAGES if finger == "thumb" else FINGER_STAGES
    return f"{side}_{finger}_{stages[stage]}"


def hand_per_finger(side: str) -> list[str]:
    """One hand's 20 joints, finger by finger (dataset order)."""
    return [_hand_joint(side, f, s) for f in FINGERS for s in range(4)]


def hands_stage_major() -> list[str]:
    """Both hands' 40 joints, stage-major, left before right (Manifold order)."""
    return [_hand_joint(side, f, s) for s in range(4) for side in ("left", "right") for f in FINGERS]


def _arm(side: str) -> list[str]:
    return [f"{side}_arm_{i}" for i in range(7)]


TORSO = [f"torso_{i}" for i in range(6)]
HEAD = ["head_0", "head_1"]

MANIFOLD_JOINT_NAMES: list[str] = _arm("left") + _arm("right") + HEAD + hands_stage_major() + TORSO
assert len(MANIFOLD_JOINT_NAMES) == 62 and len(set(MANIFOLD_JOINT_NAMES)) == 62

# Every GR00T group name we know, with its joints in the order the group stores them.
GROUP_JOINT_NAMES: dict[str, list[str]] = {
    "left_arm_joints": _arm("left"),
    "right_arm_joints": _arm("right"),
    "head_joints": HEAD,
    "neck_joints": HEAD,
    "hands_joints": hands_stage_major(),
    "left_hand_joints": hand_per_finger("left"),
    "right_hand_joints": hand_per_finger("right"),
    "torso_joints": TORSO,
}

_INDEX = {name: i for i, name in enumerate(MANIFOLD_JOINT_NAMES)}


def index_of(names: list[str]) -> np.ndarray:
    return np.array([_INDEX[n] for n in names], dtype=np.int64)


def group_indices(groups: list[str]) -> dict[str, np.ndarray]:
    """Manifold indices for each group, checking the groups cover all 62 joints once."""
    unknown = [g for g in groups if g not in GROUP_JOINT_NAMES]
    if unknown:
        raise ValueError(f"unknown GR00T joint groups {unknown}; add them to recovery/layout.py")
    out = {g: index_of(GROUP_JOINT_NAMES[g]) for g in groups}
    covered = np.concatenate(list(out.values()))
    if sorted(covered.tolist()) != list(range(62)):
        missing = sorted(set(range(62)) - set(covered.tolist()))
        raise ValueError(
            f"groups {groups} do not cover the 62 joints exactly once "
            f"(missing {[MANIFOLD_JOINT_NAMES[i] for i in missing]})"
        )
    return out


# Index arrays the detector uses.
LEFT_HAND_IDX = index_of(hand_per_finger("left"))
RIGHT_HAND_IDX = index_of(hand_per_finger("right"))
