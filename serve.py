"""Serve the failure-recovery wrapper to Manifold.

Run it through the Manifold CLI, which sets MANIFOLD_SERVER_URL:

    manifold policy serve recovery-wrapper:0.0.1 -- .venv\\Scripts\\python.exe serve.py

Environment switches (see config.py): BASE_POLICY=hold|groot, RECOVERY=0|1,
LIVE_VIEW=0|1, LOG_DIR=path.
"""

from __future__ import annotations

import winshim  # noqa: F401  (must come before manifold on Windows)

import manifold
from manifold.core import Camera, JointActionSpace, JointObservationSpec, PolicySignature, Proprioception
from manifold.core.names import CameraName

import config
from recovery.policy import RecoveryPolicy

SIGNATURE = PolicySignature(
    action_space=JointActionSpace(dof=config.DOF, gripper=None, arm_count=1, delta=False),
    proprioception=Proprioception(joint_pos=JointObservationSpec(dof=config.DOF, gripper=None, arm_count=1)),
    cameras=[Camera(name=CameraName(name), shape=config.IMAGE_SHAPE) for name in config.CAMERAS],
    instruction=True,
    chunk_size=config.CHUNK_SIZE,
    execution_steps=config.EXECUTION_STEPS,
)

if __name__ == "__main__":
    manifold.serve(RecoveryPolicy, SIGNATURE)
