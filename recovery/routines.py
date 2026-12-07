"""Recovery routines in joint space.

A routine produces (CHUNK_SIZE, DOF) chunks of absolute joint targets until it is
done, then control returns to the base policy. Add new routines here and map them
to failures in library.py. This is the file Codex should extend during the
hackathon.
"""

from __future__ import annotations

import numpy as np

import config


def _ramp(start: np.ndarray, goal: np.ndarray, steps: int) -> np.ndarray:
    """`steps` targets moving linearly from `start` (exclusive) to `goal`."""
    t = np.linspace(1.0 / steps, 1.0, steps)[:, None]
    return start[None, :] + t * (goal - start)[None, :]


def _to_chunk(targets: np.ndarray) -> np.ndarray:
    """Pad or cut a (n, DOF) array to exactly CHUNK_SIZE rows by holding the last row."""
    n = config.CHUNK_SIZE
    if len(targets) >= n:
        return targets[:n]
    pad = np.repeat(targets[-1:], n - len(targets), axis=0)
    return np.concatenate([targets, pad], axis=0)


class Routine:
    name = "routine"

    def next_chunk(self, q: np.ndarray) -> np.ndarray | None:
        """Return the next chunk for measured joints `q`, or None when finished."""
        raise NotImplementedError


class Settle(Routine):
    """Hold still for a few calls so contacts settle before anything else."""

    name = "settle"

    def __init__(self, calls: int = 1) -> None:
        self.left = calls
        self.hold: np.ndarray | None = None

    def next_chunk(self, q):
        if self.left <= 0:
            return None
        self.left -= 1
        if self.hold is None:
            self.hold = q.copy()
        return _to_chunk(self.hold[None, :])


class Retreat(Routine):
    """Back the arms off along the recorded joint history, hands kept as they are.

    Moves through the last `calls_back` recorded poses in reverse, one waypoint per
    call. The base policy then resumes from a pose it has already been in.
    """

    name = "retreat"

    def __init__(self, history: list[np.ndarray], cfg: config.RecoveryConfig = config.RECOVERY) -> None:
        back = history[-1 - cfg.retreat_calls_back : -1][::-1]
        self.waypoints = [w.copy() for w in back]
        self.steps = cfg.retreat_steps_per_waypoint

    def next_chunk(self, q):
        if not self.waypoints:
            return None
        goal = self.waypoints.pop(0)
        goal[config.HANDS] = q[config.HANDS]   # do not open or close the hands
        goal[config.NECK] = q[config.NECK]
        return _to_chunk(_ramp(q, goal, self.steps))


class WristWiggle(Routine):
    """Small sinusoidal motion of the last two joints of one arm.

    A joint-space stand-in for the spiral/wiggle search used in peg-in-hole
    insertion: it can free a part that is caught on an edge.
    """

    name = "wrist_wiggle"

    def __init__(self, arm: int, cfg: config.RecoveryConfig = config.RECOVERY) -> None:
        self.arm = arm
        self.left = cfg.wiggle_calls
        self.amp = cfg.wiggle_amplitude_rad
        self.center: np.ndarray | None = None
        self.phase = 0.0

    def next_chunk(self, q):
        if self.left <= 0:
            return None
        self.left -= 1
        if self.center is None:
            self.center = q.copy()
        sl = config.ARMS[self.arm]
        wrist = [sl.stop - 2, sl.stop - 1]
        n = config.CHUNK_SIZE
        t = self.phase + np.arange(1, n + 1) * (2 * np.pi / n)
        self.phase = float(t[-1])
        chunk = np.repeat(self.center[None, :], n, axis=0)
        chunk[:, wrist[0]] += self.amp * np.sin(t)
        chunk[:, wrist[1]] += self.amp * np.cos(t)
        return chunk


class Sequence(Routine):
    """Run routines one after another."""

    def __init__(self, *routines: Routine) -> None:
        self.routines = list(routines)
        self.name = "+".join(r.name for r in routines)

    def next_chunk(self, q):
        while self.routines:
            chunk = self.routines[0].next_chunk(q)
            if chunk is not None:
                return chunk
            self.routines.pop(0)
        return None
