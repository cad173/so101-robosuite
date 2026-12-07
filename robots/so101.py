"""SO101 arm model and runtime for robosuite."""

from pathlib import Path

import numpy as np
from robosuite.models.robots.manipulators import ManipulatorModel
from robosuite.robots import ROBOT_CLASS_MAPPING, FixedBaseRobot
from robosuite.utils import transform_utils as T

from controllers.so101_position import controller_config
from grippers.so101_gripper import SO101Gripper  # registers the native gripper
from .compat import install_joint_address_fix

install_joint_address_fix()


class SO101(ManipulatorModel):
    arms = ["right"]

    def __init__(self, idn=0):
        model_path = Path(__file__).resolve().parents[1] / "models/so101/robot.xml"
        super().__init__(str(model_path), idn=idn)

    @property
    def default_base(self):
        return "NullMount"

    @property
    def default_gripper(self):
        return {"right": "SO101Gripper"}

    @property
    def default_controller_config(self):
        return {"right": "SO101_POSITION"}

    @property
    def init_qpos(self):
        return np.deg2rad([0, -45, 15, 30])

    @property
    def arm_type(self):
        return "single"

    @property
    def base_xpos_offset(self):
        return {
            "empty": (0, 0, 0),
            "bins": (0, 0, 0),
            "table": lambda length: (-length / 2 + 0.08, 0, 0.8),
        }

    @property
    def top_offset(self):
        return np.array([0, 0, 0.45])

    @property
    def _horizontal_radius(self):
        return 0.45


class SO101Runtime(FixedBaseRobot):
    """Run the SO101 with its position-servo controller."""

    def __init__(self, *args, composite_controller_config=None, **kwargs):
        if composite_controller_config is None:
            composite_controller_config = controller_config()
        if composite_controller_config["type"] != "SO101_POSITION":
            raise ValueError("SO101 position actuators require the SO101_POSITION controller")
        super().__init__(*args, composite_controller_config=composite_controller_config, **kwargs)

    def set_gripper_mount_roll(self, angle):
        """Set a fixed roll about the native gripper's longitudinal local Z axis.

        Call while constructing the environment, before compiling its scene.
        """
        gripper = self.gripper["right"]
        quat = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])  # wxyz
        gripper.worldbody.find("body").set("quat", " ".join(map(str, quat)))
        gripper.rotation_offset = quat[[1, 2, 3, 0]]  # robosuite uses xyzw
        self.eef_rot_offset["right"] = T.quat_multiply(
            self.robot_model.hand_rotation_offset["right"], gripper.rotation_offset
        )
        self.robot_model.set_mujoco_model()

    def reset(self, deterministic=False, rng=None):
        super().reset(deterministic=deterministic, rng=rng)
        # Set the position-servo targets to the reset pose.
        for part, actuator_indices in self._ref_actuators_indexes_dict.items():
            joints = self._ref_joints_indexes_dict[part]
            qpos_indices = self.sim.model.jnt_qposadr[joints]
            self.sim.data.ctrl[actuator_indices] = self.sim.data.qpos[qpos_indices]


ROBOT_CLASS_MAPPING["SO101"] = SO101Runtime
