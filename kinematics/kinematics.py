import mujoco
import numpy as np


ARM_JOINT_NAMES = ("robot0_base", "robot0_shoulder", "robot0_elbow", "robot0_wrist")


def arm_limits(model, joints):
    joint_limits = np.array([joint.range for joint in joints])
    actuator_limits = np.array([model.actuator(name).ctrlrange for name in ARM_JOINT_NAMES])
    lower = np.maximum(joint_limits[:, 0], actuator_limits[:, 0]) + 0.02
    upper = np.minimum(joint_limits[:, 1], actuator_limits[:, 1]) - 0.02
    return lower, upper


def forward_kinematics(model, data):
    """Return the grasp center's XYZ position in robot-base coordinates."""
    mujoco.mj_kinematics(model, data)
    xyz = data.site("gripper0_right_grasp_center").xpos
    base = data.body("robot0_base")
    base_rotation = base.xmat.reshape(3, 3)
    return base_rotation.T @ (xyz - base.xpos)


def get_tool_orientation(model, planning_data):
    mujoco.mj_kinematics(model, planning_data)
    grasp_rotation = planning_data.site("gripper0_right_grasp_center").xmat.reshape(3, 3)
    return grasp_rotation[:, 0], grasp_rotation[:, 1], grasp_rotation[:, 2]


def check_collisions(model, planning_data, *, bottle_geoms=(), grasped_bottle_geoms=()):
    """Find forbidden contacts, allowing gripper contact with the grasped bottle."""
    mujoco.mj_forward(model, planning_data)
    forbidden_contacts = []

    # The base joint belongs to the first moving body, above the fixed mount.
    moving_root = int(model.jnt_bodyid[model.joint("robot0_base").id])
    robot_root = model.body("robot0_base").id
    basket_root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "basket_root")

    def belongs_to(body_id, root):
        # Includes fixed children such as the gripper's fixed jaw.
        while body_id != 0:
            if body_id == root:
                return True
            body_id = int(model.body_parentid[body_id])
        return False

    robot_bodies = {b for b in range(model.nbody) if belongs_to(b, robot_root)}
    moving_bodies = {b for b in robot_bodies if belongs_to(b, moving_root)}
    basket_bodies = {b for b in range(model.nbody) if belongs_to(b, basket_root)}

    for contact in planning_data.contact[:planning_data.ncon]:
        if contact.dist > 0:
            continue
        geom1 = model.geom(contact.geom1).name
        geom2 = model.geom(contact.geom2).name
        body1 = int(model.geom_bodyid[contact.geom1])
        body2 = int(model.geom_bodyid[contact.geom2])

        if (
            (geom1 == "table_collision" and body2 in moving_bodies)
            or (geom2 == "table_collision" and body1 in moving_bodies)
        ):
            collision_type = "table"
        elif (
            (body1 in basket_bodies and body2 in moving_bodies)
            or (body2 in basket_bodies and body1 in moving_bodies)
        ):
            collision_type = "basket"
        elif body1 in robot_bodies and body2 in robot_bodies:
            collision_type = "self"
        elif (
            (body1 in robot_bodies and contact.geom2 in bottle_geoms)
            or (body2 in robot_bodies and contact.geom1 in bottle_geoms)
        ):
            if (
                contact.geom1 in grasped_bottle_geoms and geom2.startswith("gripper0_right_")
                or contact.geom2 in grasped_bottle_geoms and geom1.startswith("gripper0_right_")
            ):
                continue
            collision_type = "bottle"
        else:
            continue

        forbidden_contacts.append({
            "type": collision_type,
            "geom1": geom1,
            "geom2": geom2,
            "distance": float(contact.dist),
        })

    return forbidden_contacts


def sample_workspace(model, planning_data, num_samples=1000, *, seed=None):
    """Sample arm configurations without moving the live robot."""
    joints = [model.joint(name) for name in ARM_JOINT_NAMES]
    arm_qpos = [joint.qposadr[0] for joint in joints]
    lower, upper = arm_limits(model, joints)

    saved_data = mujoco.MjData(model)
    mujoco.mj_copyData(saved_data, model, planning_data)
    rng = np.random.default_rng(seed)
    samples = []

    try:
        for _ in range(num_samples):
            angles = rng.uniform(lower, upper)
            planning_data.qpos[arm_qpos] = angles

            position = forward_kinematics(model, planning_data)
            axes = get_tool_orientation(model, planning_data)
            collisions = check_collisions(model, planning_data)

            samples.append({
                "angles": angles.copy(),
                "position_base": position.copy(),
                "axes_world": tuple(axis.copy() for axis in axes),
                "collisions": collisions,
                "collision_free": not collisions,
            })
    finally:
        mujoco.mj_copyData(planning_data, model, saved_data)

    return samples


def inverse_kinematics(model, data, target_pos):
    """Return one stabilized joint-angle adjustment toward a robot-base XYZ target."""
    gripper_pos = forward_kinematics(model, data)
    error = target_pos - gripper_pos

    mujoco.mj_forward(model, data)
    base_rotation = data.body("robot0_base").xmat.reshape(3, 3)

    jacp = np.zeros((3, model.nv))
    site_id = model.site("gripper0_right_grasp_center").id
    mujoco.mj_jacSite(model, data, jacp, None, site_id)

    joints = [model.joint(name) for name in ARM_JOINT_NAMES]
    arm_dofs = [joint.dofadr[0] for joint in joints]

    # Express the Jacobian in the same frame as the position error.
    jac_base = base_rotation.T @ jacp[:, arm_dofs]
    damped_matrix = jac_base @ jac_base.T + 0.05**2 * np.eye(jac_base.shape[0])
    adjustment = jac_base.T @ np.linalg.solve(damped_matrix, error)

    # Scale the whole step to preserve its direction.
    largest = np.max(np.abs(adjustment))
    if largest > 0.03:
        adjustment = adjustment * (0.03 / largest)

    q_current = data.qpos[[joint.qposadr[0] for joint in joints]]
    lower, upper = arm_limits(model, joints)
    return np.clip(q_current + adjustment, lower, upper) - q_current


def solve_ik(model, planning_data, target_pos, tolerance=0.002, max_iteration=100, *, check_for_collisions=True):
    """Solve position-only IK, leaving accepted angles in planning_data."""
    target_pos = np.asarray(target_pos, dtype=float)
    joints = [model.joint(name) for name in ARM_JOINT_NAMES]
    arm_qpos = [joint.qposadr[0] for joint in joints]
    lower, upper = arm_limits(model, joints)

    current_position = forward_kinematics(model, planning_data)
    old_error = float(np.linalg.norm(target_pos - current_position))

    def finish(success, iterations, reason):
        # Refresh derived state for the pose left in planning_data.
        mujoco.mj_forward(model, planning_data)
        return {
            "success": success,
            "angles": planning_data.qpos[arm_qpos].copy(),
            "position_error": old_error,
            "iterations": iterations,
            "reason": reason,
        }

    contacts = check_collisions(model, planning_data) if check_for_collisions else []
    if contacts:
        return finish(False, 0, contacts[0]["type"] + "_collision")
    if old_error <= tolerance:
        return finish(True, 0, "reached_tolerance")

    for iteration in range(1, max_iteration + 1):
        q_current = planning_data.qpos[arm_qpos].copy()
        try:
            adjustment = inverse_kinematics(model, planning_data, target_pos)
        except np.linalg.LinAlgError:
            return finish(False, iteration, "numerical_failure")

        if not np.isfinite(adjustment).all():
            return finish(False, iteration, "numerical_failure")

        # Backtrack from the last accepted pose by halving rejected steps.
        collision_reason = None
        step_scale = 1.0
        for _ in range(10):
            q_candidate = np.clip(q_current + step_scale * adjustment, lower, upper)
            planning_data.qpos[arm_qpos] = q_candidate
            new_position = forward_kinematics(model, planning_data)
            new_error = float(np.linalg.norm(target_pos - new_position))

            if new_error < old_error:
                contacts = check_collisions(model, planning_data) if check_for_collisions else []
                if not contacts:
                    old_error = new_error
                    break
                collision_reason = contacts[0]["type"] + "_collision"

            planning_data.qpos[arm_qpos] = q_current
            forward_kinematics(model, planning_data)
            step_scale *= 0.5
        else:
            return finish(False, iteration, collision_reason or "stalled")

        if old_error <= tolerance:
            return finish(True, iteration, "reached_tolerance")

    return finish(False, max_iteration, "iteration_limit")
