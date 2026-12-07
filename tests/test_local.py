"""Local checks that need no Manifold run, no GPU and no GR00T install.

    .venv\\Scripts\\python.exe tests\\test_local.py

1. The signature bridges to the DexBench Lite spec saved in docs/.
2. The startup probe that manifold.serve runs passes.
3. On a fake joint-space plant, each detector fires and its routine runs.
4. In shadow mode (RECOVERY=0) the detector logs but never acts.
5. The GR00T adapter maps cameras and the 62 joints correctly, for both known
   checkpoint layouts, using a fake model with the real checkpoints' modality configs.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LOG_DIR", os.path.join(tempfile.gettempdir(), "dexbench-recovery-test-logs"))

import winshim  # noqa: F401,E402

import numpy as np  # noqa: E402
from manifold.core import Benchmark, Observation  # noqa: E402
from manifold.recipes.function import check_chunk  # noqa: E402
from manifold.recipes.local import _probe_predict, _resolving_pipeline, _stateful_predict  # noqa: E402

import config  # noqa: E402
import recovery.policy as rp  # noqa: E402
from recovery import layout  # noqa: E402
from recovery.base_policy import Gr00tPolicy  # noqa: E402
from serve import SIGNATURE  # noqa: E402

SPEC = os.path.join(ROOT, "docs", "dexbench-lite-0.1.6.spec.json")
rp.LOG.echo = False  # keep test output readable; test_event_echo checks the echo


def test_signature_matches_spec() -> None:
    with open(SPEC, encoding="utf-8-sig") as f:
        benchmark = Benchmark.model_validate(json.load(f))
    pipeline = _resolving_pipeline(SIGNATURE)(benchmark)
    print(f"  pipeline resolved for {benchmark.name}: {type(pipeline).__name__}")


def test_startup_probe() -> None:
    _probe_predict(_stateful_predict(rp.RecoveryPolicy), SIGNATURE)


class Reach:
    """Fake base policy: move left-arm joint 3 toward +1.0 rad, 0.01 rad per step."""

    def predict_chunk(self, q, obs):
        steps = np.arange(1, config.CHUNK_SIZE + 1)[:, None]
        chunk = np.repeat(q[None, :], config.CHUNK_SIZE, axis=0)
        chunk[:, 3] = np.minimum(q[3] + 0.01 * steps[:, 0], 1.0)
        return chunk


def run_episode(base, block_at: float | None, hand_jump_at: int | None, calls: int = 40) -> list[str]:
    """Simulate one episode and return the routines that started."""
    rp.BASE = base
    policy = rp.RecoveryPolicy()
    policy.reset()
    q = np.zeros(config.DOF, dtype=np.float32)
    cams = {name: np.zeros(config.IMAGE_SHAPE, np.uint8) for name in config.CAMERAS}
    started = []
    for call in range(calls):
        obs = Observation(state={"joint_pos": q.copy()}, sensors=cams, instruction="test")
        before = policy.routine
        actions = check_chunk(policy.predict(obs), SIGNATURE)
        assert len(actions) == config.CHUNK_SIZE and actions[0].values.shape == (config.DOF,)
        if policy.routine is not None and policy.routine is not before:
            started.append(policy.routine.name)
        # Plant: perfect tracking of the last executed target, except a wall on joint 3.
        q = actions[config.EXECUTION_STEPS - 1].values.copy()
        if block_at is not None:
            q[3] = min(q[3], block_at)
        if hand_jump_at is not None and call == hand_jump_at:
            q[config.LEFT_HAND] += 0.5
    policy.reset()  # writes episode_end
    return started


def test_detectors() -> None:
    stuck = run_episode(rp.make_base_policy("hold"), block_at=None, hand_jump_at=None)
    print(f"  hold pose        -> {stuck}")
    assert stuck and "wrist_wiggle" in stuck[0], stuck

    jam = run_episode(Reach(), block_at=0.3, hand_jump_at=None)
    print(f"  wall at 0.3 rad  -> {jam}")
    assert jam[:2] == ["settle+wrist_wiggle", "settle+retreat"], jam

    slip = run_episode(Reach(), block_at=None, hand_jump_at=10)
    print(f"  hand jump        -> {slip}")
    assert slip and slip[0] == "settle+retreat", slip

    free = run_episode(Reach(), block_at=None, hand_jump_at=None, calls=12)
    print(f"  free motion      -> {free}")
    assert free == [], free


def _new_events(start: int) -> list[dict]:
    with open(rp.LOG.path, encoding="utf-8") as f:
        return [json.loads(line) for line in f.readlines()[start:]]


def _log_lines() -> int:
    if not os.path.exists(rp.LOG.path):
        return 0
    with open(rp.LOG.path, encoding="utf-8") as f:
        return len(f.readlines())


def test_shadow_mode() -> None:
    start = _log_lines()
    config.RECOVERY_ENABLED = False
    try:
        started = run_episode(rp.make_base_policy("hold"), block_at=None, hand_jump_at=None)
    finally:
        config.RECOVERY_ENABLED = True
    events = _new_events(start)
    detects = [e for e in events if e["event"] == "detect"]
    print(f"  shadow: routines {started}, shadow detections {len(detects)}")
    assert started == [], "shadow mode must never start a routine"
    assert detects and all(e["shadow"] for e in detects)
    assert not any(e["event"] == "recovery_start" for e in events)
    assert any(e["event"] == "episode_start" and len(e["q0"]) == 62 for e in events)
    assert any(e["event"] == "episode_end" for e in events)


def test_event_echo() -> None:
    buf = io.StringIO()
    rp.LOG.echo = True
    try:
        with redirect_stdout(buf):
            rp.LOG.write(event="echo_test")
    finally:
        rp.LOG.echo = False
    line = buf.getvalue().strip()
    assert line.startswith("RECOVERY_EVENT ") and json.loads(line.split(" ", 1)[1])["event"] == "echo_test"


# --- GR00T adapter, with fakes shaped like the real checkpoints ---------------

CSI_DEX = {  # CSI-Dex/groot-n17-dexbench-multitask: training/dexbench_config.py
    "video": ["camera_ego_left", "camera_wrist_left", "camera_wrist_right"],
    "groups": ["torso_joints", "right_arm_joints", "right_hand_joints", "left_arm_joints",
               "left_hand_joints", "neck_joints"],
    "horizon": 32,
}
RLWRLD = {  # RLWRLD/DexBench-Isaac-GR00T: examples/DexBench/rby1_wuji2_config.py defaults
    "video": ["camera_ego_left", "camera_ego_right"],
    "groups": ["left_arm_joints", "right_arm_joints", "head_joints", "hands_joints", "torso_joints"],
    "horizon": 40,
}


class FakeGr00t:
    """Stands in for gr00t.policy.Gr00tPolicy: same input checks, same output format.

    Its action for step k is the input state + 0.001 * k, group by group, so a
    correct adapter returns the measured joints (in Manifold order) at step 0.
    """

    def __init__(self, ckpt: dict) -> None:
        mc = lambda keys, n: SimpleNamespace(modality_keys=keys, delta_indices=list(range(n)))  # noqa: E731
        self.cfg = {"video": mc(ckpt["video"], 1), "state": mc(ckpt["groups"], 1),
                    "action": mc(ckpt["groups"], ckpt["horizon"]),
                    "language": mc(["annotation.human.task_description"], 1)}
        self.horizon = ckpt["horizon"]
        self.last_obs = None

    def get_modality_config(self):
        return self.cfg

    def get_action(self, obs):
        for cam in self.cfg["video"].modality_keys:
            v = obs["video"][cam]
            assert v.dtype == np.uint8 and v.ndim == 5 and v.shape[:2] == (1, 1) and v.shape[-1] == 3, v.shape
        for g in self.cfg["state"].modality_keys:
            s = obs["state"][g]
            assert s.dtype == np.float32 and s.shape == (1, 1, len(layout.GROUP_JOINT_NAMES[g])), (g, s.shape)
        assert isinstance(obs["language"]["annotation.human.task_description"][0][0], str)
        self.last_obs = obs
        k = 0.001 * np.arange(self.horizon, dtype=np.float32)[None, :, None]
        return {g: np.repeat(obs["state"][g], self.horizon, axis=1) + k for g in self.cfg["action"].modality_keys}, {}


def _obs(q):
    cams = {"head_left": np.full(config.IMAGE_SHAPE, 7, np.uint8), "head_right": np.full(config.IMAGE_SHAPE, 9, np.uint8)}
    return Observation(state={"joint_pos": q}, sensors=cams, instruction="pick the can")


def test_gr00t_adapter() -> None:
    q = (np.arange(62, dtype=np.float32) + 1) / 100  # every joint distinct
    for name, ckpt in (("CSI-Dex", CSI_DEX), ("RLWRLD", RLWRLD)):
        fake = FakeGr00t(ckpt)
        policy = Gr00tPolicy(model_factory=lambda f=fake: f)
        chunk = policy.predict_chunk(q, _obs(q))
        assert chunk.shape == (config.CHUNK_SIZE, 62)
        assert np.allclose(chunk[0], q), f"{name}: joints scrambled by the round trip"
        assert np.allclose(chunk[5] - q, 0.005), f"{name}: wrong action step order"
        sent = fake.last_obs
        assert (sent["video"]["camera_ego_left"] == 7).all()
        assert sent["language"]["annotation.human.task_description"] == [["pick the can"]]
        print(f"  {name:8s} cameras {policy.adapter.describe()['video']}")

    # Spot checks against RLWRLD's documented Manifold layout (not derived from layout.py):
    # hands 16:56 stage-major, left 5 then right 5 per stage; torso 56:62; head 14:16.
    csi = FakeGr00t(CSI_DEX)
    Gr00tPolicy(model_factory=lambda: csi).predict_chunk(q, _obs(q))
    st = {g: v[0, 0] for g, v in csi.last_obs["state"].items()}
    assert st["left_hand_joints"][0] == q[16]    # left_thumb_cmc_flex
    assert st["right_hand_joints"][0] == q[21]   # right_thumb_cmc_flex
    assert st["right_hand_joints"][1] == q[31]   # right_thumb_cmc_abd (stage 1)
    assert st["left_hand_joints"][4] == q[17]    # left_index_finger_mcp_flex
    assert np.array_equal(st["torso_joints"], q[56:62])
    assert np.array_equal(st["neck_joints"], q[14:16])
    assert np.array_equal(st["left_arm_joints"], q[0:7])
    assert (csi.last_obs["video"]["camera_wrist_left"] == 0).all(), "missing wrist camera should be black"


def test_gr00t_in_wrapper() -> None:
    fake = FakeGr00t(CSI_DEX)
    started = run_episode(Gr00tPolicy(model_factory=lambda: fake), block_at=None, hand_jump_at=None, calls=10)
    print(f"  wrapper around fake GR00T, 10 calls -> routines {started}")


if __name__ == "__main__":
    for test in (test_signature_matches_spec, test_startup_probe, test_detectors, test_shadow_mode,
                 test_event_echo, test_gr00t_adapter, test_gr00t_in_wrapper):
        print(test.__name__)
        test()
        print("  ok")
    print(f"event log: {rp.LOG.path}")
