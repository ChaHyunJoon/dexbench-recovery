"""Convert between Manifold observations/actions and GR00T's dict format.

GR00T (`gr00t.policy.Gr00tPolicy.get_action`) takes

    {"video":    {camera: uint8 (B, T, H, W, 3)},
     "state":    {group:  float32 (B, T, D)},
     "language": {key:    [[instruction]]}}

and returns {group: float32 (B, H_action, D)} in physical units (radians).
Here B = T = 1. The camera, group and language keys come from the loaded
checkpoint's own modality config, so this module never hard-codes one checkpoint.
It imports only numpy, so it is tested on Windows without GR00T installed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recovery import layout


@dataclass(frozen=True)
class ModelSpec:
    """The parts of a GR00T modality config the adapter needs."""

    video_keys: list[str]
    state_keys: list[str]
    action_keys: list[str]
    language_key: str
    action_horizon: int

    @classmethod
    def from_modality_config(cls, cfg: dict) -> ModelSpec:
        return cls(
            video_keys=list(cfg["video"].modality_keys),
            state_keys=list(cfg["state"].modality_keys),
            action_keys=list(cfg["action"].modality_keys),
            language_key=cfg["language"].modality_keys[0],
            action_horizon=len(cfg["action"].delta_indices),
        )


class Gr00tAdapter:
    def __init__(
        self,
        spec: ModelSpec,
        camera_map: dict[str, str | None],
        missing_camera: str,
        image_shape: tuple[int, int, int],
        chunk_size: int,
    ) -> None:
        if spec.action_horizon < chunk_size:
            raise ValueError(f"model predicts {spec.action_horizon} steps, fewer than chunk_size {chunk_size}")
        self.spec = spec
        self.chunk_size = chunk_size
        self.image_shape = image_shape
        self.state_idx = layout.group_indices(spec.state_keys)
        self.action_idx = layout.group_indices(spec.action_keys)

        # camera -> ("sensor", name) | ("black", None)
        self.camera_source: dict[str, tuple[str, str | None]] = {}
        self.missing: list[str] = []
        for cam in spec.video_keys:
            if cam not in camera_map:
                raise ValueError(f"checkpoint camera {cam!r} is not in config.GROOT_CAMERA_MAP")
            sensor = camera_map[cam]
            if sensor is not None:
                self.camera_source[cam] = ("sensor", sensor)
                continue
            self.missing.append(cam)
            if missing_camera == "black":
                self.camera_source[cam] = ("black", None)
            elif missing_camera.startswith("copy:"):
                self.camera_source[cam] = ("sensor", missing_camera.removeprefix("copy:"))
            else:
                raise ValueError(f"GROOT_MISSING_CAMERA must be 'black' or 'copy:<sensor>', got {missing_camera!r}")

    def describe(self) -> dict:
        """What the adapter decided, for the startup log."""
        return {
            "video": {cam: f"{kind}:{src}" if src else kind for cam, (kind, src) in self.camera_source.items()},
            "missing_cameras": self.missing,
            "state_groups": self.spec.state_keys,
            "action_groups": self.spec.action_keys,
            "language_key": self.spec.language_key,
            "action_horizon": self.spec.action_horizon,
            "chunk_size": self.chunk_size,
        }

    def to_model_obs(self, joint_pos: np.ndarray, sensors: dict, instruction: str | None) -> dict:
        q = np.asarray(joint_pos, dtype=np.float32)
        video = {}
        for cam, (kind, src) in self.camera_source.items():
            if kind == "black":
                frame = np.zeros(self.image_shape, dtype=np.uint8)
            else:
                frame = np.asarray(sensors[src], dtype=np.uint8)
            video[cam] = frame[None, None]  # (1, 1, H, W, 3)
        state = {g: q[idx][None, None, :] for g, idx in self.state_idx.items()}  # (1, 1, D)
        return {
            "video": video,
            "state": state,
            "language": {self.spec.language_key: [[instruction or ""]]},
        }

    def to_chunk(self, action: dict) -> np.ndarray:
        """GR00T action dict -> (chunk_size, 62) absolute targets in Manifold order."""
        chunk = np.empty((self.chunk_size, len(layout.MANIFOLD_JOINT_NAMES)), dtype=np.float32)
        for g, idx in self.action_idx.items():
            a = np.asarray(action[g], dtype=np.float32)
            if a.ndim != 3 or a.shape[0] != 1 or a.shape[2] != len(idx):
                raise ValueError(f"action group {g!r} has shape {a.shape}, expected (1, T, {len(idx)})")
            chunk[:, idx] = a[0, : self.chunk_size]
        return chunk
