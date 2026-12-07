from pathlib import Path

import numpy as np
from robosuite.models.grippers import GripperModel, register_gripper


@register_gripper
class SO101Gripper(GripperModel):
    def __init__(self, idn=0):
        model_path = Path(__file__).resolve().parents[1] / "models/so101/gripper.xml"
        super().__init__(str(model_path), idn=idn)

    def format_action(self, action):
        # -1 is fully closed and +1 is fully open.
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError("Expected one finite SO101 gripper aperture")
        return np.clip(action, -1, 1)

    @property
    def init_qpos(self):
        return np.array([1.0])

    @property
    def _important_sites(self):
        return {
            "grip_site": "gripperframe",
            "grip_cylinder": "gripperframe",
            "ee": "gripperframe",
        }

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["so101_geom_27"],
            "left_fingerpad": ["so101_geom_27"],
            "right_finger": ["so101_geom_29"],
            "right_fingerpad": ["so101_geom_29"],
        }
