"""Settings for the DexBench failure-recovery wrapper.

The joint layout and camera names come from the DexBench Lite 0.1.6 spec
(docs/dexbench-lite-0.1.6.spec.json), manifold-sdk's `rby1_wuji2_joint_absolute`
embodiment and RLWRLD's DexBench layout (see recovery/layout.py). The detector
thresholds are starting guesses: tune them against the replays of a real run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from recovery import layout

# --- Embodiment: RB-Y1 + two Wuji2 hands, 62 absolute joint targets (radians) ---
# Order: left arm 7, right arm 7, head 2, hands 40 (stage-major), torso 6.
DOF = 62
LEFT_ARM = slice(0, 7)
RIGHT_ARM = slice(7, 14)
NECK = slice(14, 16)
HANDS = slice(16, 56)
# The hands are interleaved stage by stage, so each hand is an index array, not a slice.
LEFT_HAND = layout.LEFT_HAND_IDX
RIGHT_HAND = layout.RIGHT_HAND_IDX
TORSO = slice(56, 62)
ARMS = [LEFT_ARM, RIGHT_ARM]

# --- Cameras published by DexBench Lite / EA 0.1.6 (no wrist cameras) ---
CAMERAS = ("head_left", "head_right")
IMAGE_SHAPE = (360, 640, 3)

# --- Action chunking ---
# The policy returns CHUNK_SIZE actions; EXECUTION_STEPS of them run (at 30 Hz)
# before predict() is called again. 16 matches how the GR00T DexBench checkpoints
# are evaluated. A smaller value lets the detector react sooner but calls GR00T
# more often. Keep it identical in the baseline and the recovery run.
CHUNK_SIZE = 16
EXECUTION_STEPS = int(os.environ.get("EXECUTION_STEPS", "16"))
STEP_SECONDS = 1 / 30
assert 1 <= EXECUTION_STEPS <= CHUNK_SIZE

# --- GR00T base policy (BASE_POLICY=groot) ---
GROOT_MODEL_PATH = os.environ.get("GROOT_MODEL_PATH", "/opt/models/groot")
GROOT_EMBODIMENT_TAG = os.environ.get("GROOT_EMBODIMENT_TAG", "NEW_EMBODIMENT")
GROOT_DEVICE = os.environ.get("GROOT_DEVICE", "cuda:0")
# Python file that registers the checkpoint's modality config, if it ships one
# (CSI-Dex: training/dexbench_config.py). Empty or missing file -> skipped.
GROOT_MODALITY_CONFIG = os.environ.get(
    "GROOT_MODALITY_CONFIG", os.path.join(GROOT_MODEL_PATH, "training", "dexbench_config.py")
)
# GR00T camera name -> Manifold sensor name. None = DexBench does not render it.
GROOT_CAMERA_MAP: dict[str, str | None] = {
    "camera_ego_left": "head_left",
    "camera_ego_right": "head_right",
    "camera_wrist_left": None,
    "camera_wrist_right": None,
}
# What to feed a camera the checkpoint wants but DexBench does not publish:
# "black" (zeros) or "copy:<sensor>", e.g. "copy:head_left".
GROOT_MISSING_CAMERA = os.environ.get("GROOT_MISSING_CAMERA", "black")


@dataclass(frozen=True)
class DetectorConfig:
    # Counted in predict calls: one call = EXECUTION_STEPS / 30 s (0.53 s at 16).
    warmup_calls: int = 6            # ignore the first calls of an episode
    stuck_window: int = 8            # calls (~4.3 s at 16 steps/call)
    stuck_eps_rad: float = 0.01      # max arm joint change over the window
    jam_error_rad: float = 0.08      # |commanded - measured| on an arm joint
    jam_calls: int = 3               # consecutive calls above jam_error_rad
    grasp_jump_rad: float = 0.25     # mean hand-joint change within one call
    cooldown_calls: int = 6          # calls to wait after a recovery ends


@dataclass(frozen=True)
class RecoveryConfig:
    max_recoveries_per_episode: int = 3
    retreat_calls_back: int = 6      # how many recorded poses to back off through
    retreat_steps_per_waypoint: int = 8
    wiggle_amplitude_rad: float = 0.03
    wiggle_calls: int = 4


DETECTOR = DetectorConfig()
RECOVERY = RecoveryConfig()

# --- Runtime switches (environment variables) ---
BASE_POLICY = os.environ.get("BASE_POLICY", "hold")       # hold | groot
# RECOVERY=1: detect and recover. RECOVERY=0: baseline. The base policy alone acts,
# and the detector still runs in shadow mode, logging what it would have done.
RECOVERY_ENABLED = os.environ.get("RECOVERY", "1") != "0"
LIVE_VIEW = os.environ.get("LIVE_VIEW", "0") == "1"        # show head cameras in a window
LOG_DIR = os.environ.get("LOG_DIR", os.path.join(os.path.dirname(__file__), "logs"))
