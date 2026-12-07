"""Use robosuite controller system but send radians to MuJoCo position servos."""

import numpy as np
from robosuite.controllers.composite.composite_controller import CompositeController, register_composite_controller
from robosuite.controllers.parts.controller import Controller
from robosuite.controllers.parts.generic.joint_pos import JointPositionController
from robosuite.controllers.parts.controller_factory import controller_factory


class PositionServoController(JointPositionController):
    def update(self, force=False):
        if not (self.new_update or force):
            return

        if not self.lite_physics or force:
            self.sim.forward()

        if self.ref_name is not None:
            self.update_reference_data()

        self.joint_pos = np.array(self.sim.data.qpos[self.qpos_index])
        self.joint_vel = np.array(self.sim.data.qvel[self.qvel_index])
        self.new_update = False

    def set_goal(self, action, set_qpos=None):
        action = np.asarray(action, dtype=float)

        if action.shape != (self.control_dim,) or not np.isfinite(action).all():
            raise ValueError("Expected four finite SO101 arm target angles")

        self.update()
        target = action if set_qpos is None else set_qpos
        self.goal_qpos = np.clip(target, self.actuator_min, self.actuator_max)

    def run_controller(self):
        self.update()
        if self.goal_qpos is None:
            self.reset_goal()
        Controller.run_controller(self)
        return self.goal_qpos.copy()


@register_composite_controller
class SO101PositionController(CompositeController):
    name = "SO101_POSITION"

    def _init_controllers(self):
        for part, params in self.part_controller_config.items():
            if part in self.arms:
                self.part_controllers[part] = PositionServoController(**params)
            else:
                self.part_controllers[part] = controller_factory(part, params["type"], params)


def controller_config():
    return {
        "type": "SO101_POSITION",
        "body_parts": {"right": {
            "type": "JOINT_POSITION", "input_type": "absolute", "interpolation": None,
            "input_min": [-1.91986, -1.74533, -1.69, -1.65806],
            "input_max": [1.91986, 1.74533, 1.69, 1.65806],
            "gripper": {"type": "GRIP"},
        }},
    }
