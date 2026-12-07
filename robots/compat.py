"""Guarded robosuite 1.5.2 / MuJoCo 3.17 enum compatibility workaround.

Explicit SO101 imports enable this process-local fix; installed files stay intact.
"""

import mujoco
import numpy as np
from robosuite.utils.binding_utils import MjModel


def install_joint_address_fix():
    # MuJoCo 3.17 enum == numpy scalar can differ from scalar == enum.
    # robosuite's `joint_type in (enum, enum)` uses the former comparison.
    if np.int32(3) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
        return

    def address(model, name, velocity=False):
        index = model.joint_name2id(name)
        joint_type = int(model.jnt_type[index])
        start = int((model.jnt_dofadr if velocity else model.jnt_qposadr)[index])
        dimensions = {0: 6 if velocity else 7, 1: 3 if velocity else 4, 2: 1, 3: 1}
        size = dimensions[joint_type]
        return start if size == 1 else (start, start + size)

    def get_joint_qpos_addr(self, name):
        return address(self, name)

    def get_joint_qvel_addr(self, name):
        return address(self, name, velocity=True)

    MjModel.get_joint_qpos_addr = get_joint_qpos_addr
    MjModel.get_joint_qvel_addr = get_joint_qvel_addr
