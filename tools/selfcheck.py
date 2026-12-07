"""Check a built policy image before it costs Manifold credits.

Run inside the image (the GitHub workflow does this on a CPU-only runner):

    python tools/selfcheck.py [--expect-recovery 0|1] [--full]

1. layout     the 62-joint name tables are consistent
2. processor  the checkpoint's processor loads offline; its cameras and joint groups
              map onto DexBench; one synthetic observation goes through GR00T's own
              preprocessing (images, Cosmos tokenizer, normalisation statistics)
3. server     manifold's startup probe passes and the signature bridges to the
              DexBench Lite spec (with the HoldPose base policy, so no GPU)
4. --full     loads GR00T (GROOT_DEVICE, e.g. cpu) and runs one real forward pass
              through the wrapper. Slow and memory hungry on CPU (~16 GB RAM).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def step(name: str) -> None:
    print(f"\n=== {name}", flush=True)


def check_layout() -> None:
    import numpy as np

    from recovery import layout

    hands = np.concatenate([layout.LEFT_HAND_IDX, layout.RIGHT_HAND_IDX])
    assert sorted(hands.tolist()) == list(range(16, 56)), "hand indices must cover 16:56 once"
    for groups in (["left_arm_joints", "right_arm_joints", "head_joints", "hands_joints", "torso_joints"],
                   ["torso_joints", "right_arm_joints", "right_hand_joints", "left_arm_joints",
                    "left_hand_joints", "neck_joints"]):
        layout.group_indices(groups)
    print("ok: both known GR00T DexBench layouts cover the 62 joints exactly once")


def synthetic_obs(seed: int = 0):
    import numpy as np
    from manifold.core import Observation

    import config

    rng = np.random.default_rng(seed)
    cams = {c: rng.integers(0, 255, config.IMAGE_SHAPE, dtype=np.uint8) for c in config.CAMERAS}
    q = (0.05 * rng.standard_normal(config.DOF)).astype(np.float32)
    instruction = "Pick one fruit from the produce display and place it in the basket."
    return Observation(state={"joint_pos": q}, sensors=cams, instruction=instruction)


def check_processor() -> None:
    import gr00t.model  # noqa: F401  (registers the GR00T model/processor classes)
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData
    from transformers import AutoProcessor

    import config
    from recovery.adapter import Gr00tAdapter, ModelSpec
    from recovery.base_policy import _register_modality_config

    _register_modality_config()
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(config.GROOT_MODEL_PATH)
    proc.eval()
    tag = EmbodimentTag.resolve(config.GROOT_EMBODIMENT_TAG)
    cfg = {k: v for k, v in proc.get_modality_configs()[tag.value].items() if k != "rl_info"}
    spec = ModelSpec.from_modality_config(cfg)
    adapter = Gr00tAdapter(spec, config.GROOT_CAMERA_MAP, config.GROOT_MISSING_CAMERA,
                           config.IMAGE_SHAPE, config.CHUNK_SIZE)
    print(json.dumps(adapter.describe(), indent=1))
    if adapter.missing:
        print(f"WARNING: the checkpoint expects cameras DexBench does not publish: {adapter.missing}; "
              f"they get GROOT_MISSING_CAMERA={config.GROOT_MISSING_CAMERA!r}")

    obs = synthetic_obs()
    model_obs = adapter.to_model_obs(obs.state["joint_pos"], obs.sensors, obs.instruction)
    # Same steps as gr00t.policy.Gr00tPolicy._get_action, minus the model call.
    step_data = VLAStepData(
        images={k: v[0] for k, v in model_obs["video"].items()},
        states={k: v[0] for k, v in model_obs["state"].items()},
        actions={},
        text=model_obs["language"][spec.language_key][0][0],
        embodiment=tag,
    )
    processed = proc([{"type": MessageType.EPISODE_STEP.value, "content": step_data}])
    keys = sorted(processed.keys()) if hasattr(processed, "keys") else type(processed).__name__
    print(f"ok: processor loaded offline in {time.time() - t0:.1f}s and preprocessed one observation ({keys})")


def check_server(expect_recovery: str | None) -> None:
    import config
    import recovery.policy as rp
    from manifold.core import Benchmark
    from manifold.recipes.local import _probe_predict, _resolving_pipeline, _stateful_predict
    from serve import SIGNATURE

    with open(os.path.join(ROOT, "docs", "dexbench-lite-0.1.6.spec.json"), encoding="utf-8-sig") as f:
        benchmark = Benchmark.model_validate(json.load(f))
    _resolving_pipeline(SIGNATURE)(benchmark)
    _probe_predict(_stateful_predict(rp.RecoveryPolicy), SIGNATURE)
    print(f"ok: startup probe passes; signature bridges to {benchmark.name}; "
          f"RECOVERY={'1' if config.RECOVERY_ENABLED else '0'} EXECUTION_STEPS={config.EXECUTION_STEPS} "
          f"MANIFOLD_SERVER_URL={os.environ.get('MANIFOLD_SERVER_URL')}")
    if expect_recovery is not None:
        want = expect_recovery == "1"
        assert config.RECOVERY_ENABLED == want, f"image has RECOVERY={config.RECOVERY_ENABLED}, expected {want}"


def check_full() -> None:
    import numpy as np

    import config
    import recovery.policy as rp

    obs = synthetic_obs(1)
    q = obs.state["joint_pos"]
    t0 = time.time()
    chunk = rp.BASE.predict_chunk(q, obs)
    dt = time.time() - t0
    assert chunk.shape == (config.CHUNK_SIZE, config.DOF), chunk.shape
    assert np.isfinite(chunk).all(), "GR00T returned non-finite actions"
    step0 = np.abs(chunk[0] - q)
    print(f"ok: GR00T forward on {config.GROOT_DEVICE} took {dt:.1f}s; chunk {chunk.shape}; "
          f"|first target - q| max {step0.max():.3f} rad, mean {step0.mean():.3f} rad")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--expect-recovery", choices=["0", "1"])
    p.add_argument("--full", action="store_true")
    p.add_argument("--skip-processor", action="store_true", help="for machines without GR00T installed")
    a = p.parse_args()
    # Steps 1-3 use the weightless HoldPose base policy; --full loads GR00T.
    os.environ["BASE_POLICY"] = "groot" if a.full else "hold"

    step("1. layout")
    check_layout()
    if not a.skip_processor:
        step("2. processor (offline)")
        check_processor()
    step("3. server probe")
    check_server(a.expect_recovery)
    if a.full:
        step("4. full GR00T forward pass")
        check_full()
    print("\nselfcheck passed")


if __name__ == "__main__":
    main()
