"""GR00T N1.7 modality config: DexBench with the two head cameras only.

Same as the CSI-Dex checkpoint's training/dexbench_config.py, except for the cameras:
camera_ego_left + camera_ego_right, the two sensors Manifold's DexBench publishes
(head_left, head_right), instead of camera_ego_left + both wrist cameras.

State/action: the 62 joints DexBench drives (the dataset's 66-D vector without the four
wheel joints), in dataset order: torso 4:10, right arm 10:17, right hand 17:37,
left arm 37:44, left hand 44:64, neck 64:66. Absolute joint positions, 30 fps.
ACTION_HORIZON (default 32) as in the CSI-Dex run; the wrapper executes the first 16.

The fine-tuned checkpoint ships this file as training/dexbench_config.py, where the
wrapper (config.GROOT_MODALITY_CONFIG) looks for it.
"""

import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

H = int(os.environ.get("ACTION_HORIZON", "32"))
KEYS = ["torso_joints", "right_arm_joints", "right_hand_joints", "left_arm_joints", "left_hand_joints", "neck_joints"]
ABS = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["camera_ego_left", "camera_ego_right"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=KEYS),
    "action": ModalityConfig(delta_indices=list(range(H)), modality_keys=KEYS, action_configs=[ABS] * len(KEYS)),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
