"""The wrapper: base policy + failure detector + recovery library.

manifold creates one RecoveryPolicy per shard and calls reset() at the start of
every episode, then predict() every EXECUTION_STEPS sim steps.

    predict(obs)
      1. record the measured joints
      2. if a recovery routine is running, return its next chunk
      3. else check for a failure; on a detection, start a routine
      4. else return the base policy's chunk

With RECOVERY=0 (the baseline) step 2 never happens and step 3 only logs: the
detector runs in shadow mode, so the baseline run also measures how often the
detector would have fired, and whether those episodes failed.
"""

from __future__ import annotations

import itertools
import threading
import time

import numpy as np

import winshim  # noqa: F401  (must come before manifold on Windows)
from manifold.core.values import Action

import config
from recovery import library
from recovery.base_policy import make_base_policy
from recovery.detector import FailureDetector
from recovery.logger import EventLog
from recovery.routines import Routine

# The instruction manifold.serve's startup probe sends; its calls are not episodes.
PROBE_INSTRUCTION = "probe"

# Shared by all shards: load the base policy (and its weights) once.
LOG = EventLog(config.LOG_DIR)
BASE = make_base_policy(config.BASE_POLICY)
LOG.write(
    event="startup",
    recovery=config.RECOVERY_ENABLED,
    chunk_size=config.CHUNK_SIZE,
    execution_steps=config.EXECUTION_STEPS,
    base=BASE.describe() if hasattr(BASE, "describe") else type(BASE).__name__,
)

_shard_ids = itertools.count()
_viewer = None
_viewer_shard: int | None = None
_viewer_lock = threading.Lock()


def _get_viewer():
    global _viewer
    with _viewer_lock:
        if _viewer is None and config.LIVE_VIEW:
            from recovery.viewer import LiveViewer
            _viewer = LiveViewer()
        return _viewer


class RecoveryPolicy:
    def __init__(self) -> None:
        self.shard = next(_shard_ids)
        self.episode = -1
        self.detector = FailureDetector()

    def reset(self) -> None:
        self._end_episode()
        self.episode += 1
        self.calls = 0
        self.history: list[np.ndarray] = []
        self.commanded: np.ndarray | None = None
        self.routine: Routine | None = None
        self.recoveries = 0
        self.detections = 0
        self.recovery_calls = 0
        self.base_seconds = 0.0
        self.attempts: dict[str, int] = {}
        self.instruction: str | None = None
        self.detector.reset()

    def _end_episode(self) -> None:
        if self.episode < 0 or self.calls == 0 or self.instruction == PROBE_INSTRUCTION:
            return
        base_calls = self.calls - self.recovery_calls
        LOG.write(event="episode_end", shard=self.shard, episode=self.episode,
                  calls=self.calls, detections=self.detections, recoveries=self.recoveries,
                  recovery_calls=self.recovery_calls,
                  base_ms_mean=round(1000 * self.base_seconds / max(base_calls, 1), 1))

    def predict(self, obs) -> Action:
        self.calls += 1
        q = np.asarray(obs.state["joint_pos"], dtype=np.float32).copy()
        self.history.append(q)
        if self.calls == 1:
            self.instruction = obs.instruction
            if obs.instruction != PROBE_INSTRUCTION:
                # q0 lets us check the joint order against the dataset's first frames.
                LOG.write(event="episode_start", shard=self.shard, episode=self.episode,
                          recovery=config.RECOVERY_ENABLED, instruction=obs.instruction,
                          q0=[round(float(x), 4) for x in q])

        chunk = self._recovery_step(q, obs)
        status = f"RECOVERY: {self.routine.name}" if chunk is not None and self.routine else "base"
        if chunk is None:
            t0 = time.perf_counter()
            chunk = BASE.predict_chunk(q, obs)
            self.base_seconds += time.perf_counter() - t0
        else:
            self.recovery_calls += 1

        chunk = np.asarray(chunk, dtype=np.float32)
        self.commanded = chunk[config.EXECUTION_STEPS - 1].copy()
        self._show(obs, status)
        return Action.from_array(chunk)

    def _recovery_step(self, q: np.ndarray, obs) -> np.ndarray | None:
        if self.routine is not None:
            chunk = self.routine.next_chunk(q)
            if chunk is not None:
                return chunk
            LOG.write(event="recovery_end", shard=self.shard, episode=self.episode,
                      call=self.calls, routine=self.routine.name)
            self.routine = None
            self.detector.start_cooldown()
            return None

        detection = self.detector.check(self.history, self.commanded)
        if detection is None:
            return None
        self.detections += 1
        LOG.write(event="detect", shard=self.shard, episode=self.episode, call=self.calls,
                  failure=detection.failure, arm=detection.arm,
                  shadow=not config.RECOVERY_ENABLED, **detection.detail)
        if not config.RECOVERY_ENABLED:
            self.detector.start_cooldown()  # shadow mode: log once, do not act
            return None
        if self.recoveries >= config.RECOVERY.max_recoveries_per_episode:
            self.detector.start_cooldown()
            return None
        attempt = self.attempts.get(detection.failure, 0)
        self.attempts[detection.failure] = attempt + 1
        self.recoveries += 1
        self.routine = library.choose(detection, self.history, attempt)
        LOG.write(event="recovery_start", shard=self.shard, episode=self.episode,
                  call=self.calls, routine=self.routine.name, attempt=attempt)
        return self.routine.next_chunk(q)

    def _show(self, obs, status: str) -> None:
        global _viewer_shard
        if not config.LIVE_VIEW or obs.instruction == PROBE_INSTRUCTION:
            return
        if _viewer_shard is None:
            _viewer_shard = self.shard  # follow the first real shard only
        if self.shard != _viewer_shard:
            return
        viewer = _get_viewer()
        left = obs.sensors.get("head_left")
        right = obs.sensors.get("head_right")
        if viewer is not None and left is not None and right is not None:
            viewer.show(left, right, f"ep {self.episode}  call {self.calls}  {status}")
