"""Base policies that the recovery wrapper calls.

A base policy maps an observation to a (CHUNK_SIZE, DOF) array of absolute joint
targets in Manifold's joint order. `HoldPose` needs no weights and is for testing
the pipeline end to end. `Gr00tPolicy` runs a GR00T N1.7 DexBench checkpoint
in-process, unchanged: the wrapper only converts its inputs and outputs.
"""

from __future__ import annotations

import os
import runpy
import threading
import time
from typing import Protocol

import numpy as np

import config
from recovery.adapter import Gr00tAdapter, ModelSpec


class BasePolicy(Protocol):
    def predict_chunk(self, joint_pos: np.ndarray, obs) -> np.ndarray: ...


class HoldPose:
    """Hold the current joint positions. The robot stays still."""

    def describe(self) -> dict:
        return {"base_policy": "hold"}

    def predict_chunk(self, joint_pos: np.ndarray, obs) -> np.ndarray:
        return np.repeat(joint_pos[None, :], config.CHUNK_SIZE, axis=0)


class Gr00tPolicy:
    """GR00T N1.7 fine-tuned on DexBench, loaded once per process.

    Needs the Isaac-GR00T package (NVIDIA/Isaac-GR00T at the commit the checkpoint
    was trained with, Python 3.12, Linux, CUDA). It is imported here, not at module level, so the wrapper and its tests
    still import on Windows. manifold calls predict from one thread per shard, so
    `_lock` serialises all GPU work.
    """

    _lock = threading.Lock()

    def __init__(self, model_factory=None) -> None:
        """`model_factory` returns an object with get_action/get_modality_config.

        It defaults to the real GR00T loader. Tests pass a fake.
        """
        t0 = time.time()
        self.model = (model_factory or _load_gr00t)()
        spec = ModelSpec.from_modality_config(self.model.get_modality_config())
        self.adapter = Gr00tAdapter(
            spec,
            camera_map=config.GROOT_CAMERA_MAP,
            missing_camera=config.GROOT_MISSING_CAMERA,
            image_shape=config.IMAGE_SHAPE,
            chunk_size=config.CHUNK_SIZE,
        )
        self.load_seconds = round(time.time() - t0, 1)

    def describe(self) -> dict:
        return {"base_policy": "groot", "model_path": config.GROOT_MODEL_PATH,
                "load_seconds": self.load_seconds, **self.adapter.describe()}

    def predict_chunk(self, joint_pos: np.ndarray, obs) -> np.ndarray:
        model_obs = self.adapter.to_model_obs(joint_pos, obs.sensors, obs.instruction)
        with self._lock:
            action, _info = self.model.get_action(model_obs)
        return self.adapter.to_chunk(action)


_registered = False


def _register_modality_config() -> None:
    """Run the checkpoint's modality-config file once, as its model card asks.

    GR00T allows one NEW_EMBODIMENT registration per process, hence the guard.
    """
    global _registered
    if not _registered and config.GROOT_MODALITY_CONFIG and os.path.isfile(config.GROOT_MODALITY_CONFIG):
        runpy.run_path(config.GROOT_MODALITY_CONFIG)
    _registered = True


def _load_gr00t():
    from gr00t.policy import Gr00tPolicy as _Gr00t  # Linux image only

    _register_modality_config()
    return _Gr00t(
        embodiment_tag=config.GROOT_EMBODIMENT_TAG,
        model_path=config.GROOT_MODEL_PATH,
        device=config.GROOT_DEVICE,
        strict=True,
    )


def make_base_policy(name: str) -> BasePolicy:
    if name == "hold":
        return HoldPose()
    if name == "groot":
        return Gr00tPolicy()
    raise ValueError(f"unknown BASE_POLICY {name!r}; use 'hold' or 'groot'")
