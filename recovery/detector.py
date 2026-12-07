"""Failure detection from proprioception only.

DexBench gives the policy two head cameras and 62 joint positions, not object
poses, so these detectors use indirect signals:

- JAMMED: an arm cannot reach the joint targets we sent, for several calls in a
  row. Typical of pushing a part against an edge during insertion.
- STUCK: the arms have barely moved for a while (the base policy stalled).
- GRASP_CHANGE: the mean hand-joint position jumped within one call, a proxy for
  a part slipping out (fingers close on nothing) or being knocked loose.

All thresholds live in config.DetectorConfig and need tuning on real replays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from manifold.lib.compat import StrEnum  # works on any Python manifold-sdk supports (>=3.10)

import config


class Failure(StrEnum):
    JAMMED = "jammed"
    STUCK = "stuck"
    GRASP_CHANGE = "grasp_change"


@dataclass(frozen=True)
class Detection:
    failure: Failure
    arm: int          # 0 = left, 1 = right: the arm the failure concerns
    detail: dict


class FailureDetector:
    def __init__(self, cfg: config.DetectorConfig = config.DETECTOR) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.jam_count = [0, 0]
        self.cooldown = 0

    def start_cooldown(self) -> None:
        self.cooldown = self.cfg.cooldown_calls
        self.jam_count = [0, 0]

    def check(self, history: list[np.ndarray], commanded: np.ndarray | None) -> Detection | None:
        """Check the latest state.

        `history` holds the measured joint positions at each predict call, newest
        last. `commanded` is the joint target that should have been reached at the
        newest measurement (the last action that ran), or None on the first call.
        """
        self.calls += 1
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        if self.calls <= self.cfg.warmup_calls or len(history) < 2:
            return None
        q = history[-1]

        tracking = True  # the arms reached the targets we sent
        if commanded is not None:
            for arm, sl in enumerate(config.ARMS):
                err = float(np.max(np.abs(commanded[sl] - q[sl])))
                if err > self.cfg.jam_error_rad:
                    tracking = False
                self.jam_count[arm] = self.jam_count[arm] + 1 if err > self.cfg.jam_error_rad else 0
                if self.jam_count[arm] >= self.cfg.jam_calls:
                    return Detection(Failure.JAMMED, arm, {"max_error_rad": round(err, 4)})

        for arm, sl in enumerate((config.LEFT_HAND, config.RIGHT_HAND)):
            jump = float(abs(np.mean(q[sl]) - np.mean(history[-2][sl])))
            if jump > self.cfg.grasp_jump_rad:
                return Detection(Failure.GRASP_CHANGE, arm, {"mean_hand_jump_rad": round(jump, 4)})

        # STUCK means the base policy itself stopped commanding motion. When the
        # arms are blocked (not tracking), wait for JAMMED instead.
        w = self.cfg.stuck_window
        if tracking and len(history) > w:
            moves = [float(np.max(np.abs(q[sl] - history[-1 - w][sl]))) for sl in config.ARMS]
            if max(moves) < self.cfg.stuck_eps_rad:
                return Detection(Failure.STUCK, int(np.argmin(moves)), {"max_arm_move_rad": round(max(moves), 5)})
        return None
