import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import mujoco
from scipy.optimize import least_squares

from kinematics.kinematics import (
    ARM_JOINT_NAMES, arm_limits, check_collisions, forward_kinematics, solve_ik,
)


class MotionError(RuntimeError):
    """An expected failure to plan, execute, or verify a motion."""


@dataclass(frozen=True)
class PickupAttempt:
    placed: tuple[str, ...]
    reason: str | None = None
    halted: bool = False


@dataclass(frozen=True)
class PickupOutcome:
    placed: tuple[str, ...]
    unresolved: dict[str, str]


@dataclass
class _Target:
    attempts: int = 0
    reason: str | None = None


def run_pick_and_place(pickup, detect):
    """Select targets, limit retries, and report which pickups completed."""
    targets = {name: _Target() for name in pickup.prepare()}
    placed = ()
    halt_reason = None

    # keep looping while there are still targets to place
    while len(placed) < len(targets):

        eligible = set()
        for name, target in targets.items():
            if name not in placed and target.attempts < 2:
                eligible.add(name)

        if not eligible:
            break

        # give camera 30 chances to id object
        for _ in range(30):
            matched = pickup.observe_targets(detect)
            candidates = [name for name in matched if name in eligible]
            if candidates:
                break
        if not candidates:
            break

        # give an untried object priority over retrying a failed pickup
        untried = [name for name in candidates if targets[name].attempts == 0]
        name = max(untried or candidates, key=lambda name: matched[name].confidence)
        detection = matched[name]
        target = targets[name]
        target.attempts += 1
        print(f"Picking {name} (confidence {detection.confidence:.2f})")
        attempt = pickup.attempt(name, detection.footprint_world, placed)
        target.reason = attempt.reason
        if attempt.reason:
            print(f"{name}: {attempt.reason}")


        placed = attempt.placed
        if attempt.halted:
            halt_reason = attempt.reason
            break

    unresolved = {}
    for name, target in targets.items():
        if name not in placed:
            reason = target.reason or halt_reason or "No eligible detection"
            unresolved[name] = reason

    return PickupOutcome(placed, unresolved)


# Move the robot one step, then wait if needed to keep it from running too fast
def step_at_normal_speed(env, action, *, validate=None):
    start = time.monotonic()
    obs, _, _, _ = env.step(action)
    if validate is not None:
        validate()
    preview = getattr(env, "preview_frame", None)
    if preview is not None:
        preview(obs)

    if env.has_renderer:
        env.render()

    if getattr(env, "realtime", True):
        remaining = 1 / env.control_freq - (time.monotonic() - start)
        time.sleep(max(0.0, remaining))


def joint_path(start, goal, max_step_radians):
    largest_movement = np.max(np.abs(goal - start))
    steps = max(1, int(np.ceil(largest_movement / max_step_radians)))
    return np.linspace(start, goal, steps + 1)


class ArmMotion:
    """Plan on scratch data and verify motion against the live arm."""

    def __init__(self, env):
        self.env = env
        self.model = env.sim.model._model
        self.live = env.sim.data._data
        self.planning = mujoco.MjData(self.model)
        self.base = self.live.body("robot0_base")
        self.grasp_center = self.live.site("gripper0_right_grasp_center")
        joints = [self.model.joint(name) for name in ARM_JOINT_NAMES]
        self.joint_indices = [joint.qposadr[0] for joint in joints]
        self.lower, self.upper = arm_limits(self.model, joints)

    @property
    def angles(self):
        return self.live.qpos[self.joint_indices]

    def solve_open(self, target_base):
        result = solve_ik(self.model, self.planning, target_base)
        if not result["success"]:
            raise MotionError(f"solve failed ({result['reason']})")
        return result["angles"]

    def solve_loaded(self, target_base):
        def position_residual(angles):
            self.planning.qpos[self.joint_indices] = angles
            return forward_kinematics(self.model, self.planning) - target_base

        seed = np.clip(self.angles, self.lower, self.upper)
        result = least_squares(
            position_residual, seed, bounds=(self.lower, self.upper), max_nfev=100,
        )
        if np.linalg.norm(result.fun) > 0.002:
            raise MotionError("could not reach the carrying position")
        return result.x

    def move_to(self, target_world, *, solve: Callable[[np.ndarray], np.ndarray], stage,
                gripper_aperture, max_step_radians, settle_steps, bottle_geoms, after_step=None):
        
        mujoco.mj_forward(self.model, self.live)
        mujoco.mj_copyData(self.planning, self.model, self.live)
        target_base = self.base.xmat.reshape(3, 3).T @ (target_world - self.base.xpos)
        try:
            goal = solve(target_base)
        except MotionError as exc:
            raise MotionError(f"{stage}: {exc}") from exc

        self._execute_goal(
            goal, stage=stage, gripper_aperture=gripper_aperture,
            max_step_radians=max_step_radians, settle_steps=settle_steps,
            bottle_geoms=bottle_geoms, after_step=after_step,
        )
        error_mm = np.linalg.norm(target_base - forward_kinematics(self.model, self.live)) * 1000
        if error_mm > 2.0:
            raise MotionError(
                f"{stage}: arm did not reach its target within 2 mm ({error_mm:.2f} mm error)"
            )
        return goal, error_mm

    def move_joints(self, goal, *, stage, gripper_aperture, max_step_radians,
                    settle_steps, bottle_geoms, tolerance_radians):
        
        mujoco.mj_copyData(self.planning, self.model, self.live)
        self._execute_goal(
            goal, stage=stage, gripper_aperture=gripper_aperture,
            max_step_radians=max_step_radians, settle_steps=settle_steps,
            bottle_geoms=bottle_geoms,
        )
        error = np.max(np.abs(goal - self.angles))
        if not np.isfinite(error) or error > tolerance_radians:
            raise MotionError(
                f"{stage}: arm did not reach the joint target within "
                f"{tolerance_radians:.3f} rad ({error:.3f} rad error)"
            )

    def _execute_goal(self, goal, *, stage, gripper_aperture, max_step_radians,
                      settle_steps, bottle_geoms, after_step=None):
        
        path = joint_path(self.angles, goal, max_step_radians)
        for angles in path:
            self.planning.qpos[self.joint_indices] = angles
            contacts = check_collisions(self.model, self.planning, bottle_geoms=bottle_geoms)
            if contacts:
                raise MotionError(f"{stage} path blocked by {contacts[0]['type']} contact")

        # The arm starts at the first waypoint.
        waypoints = [*path[1:], *([path[-1]] * settle_steps)]
        for angles in waypoints:
            self.step_checked(
                np.r_[angles, gripper_aperture], stage=stage, bottle_geoms=bottle_geoms,
                after_step=after_step,
            )

    def check_contacts(self, *, stage, bottle_geoms, grasped_bottle_geoms=()):
        
        contacts = check_collisions(
            self.model, self.live, bottle_geoms=bottle_geoms, grasped_bottle_geoms=grasped_bottle_geoms,
        )
        if contacts:
            raise MotionError(f"{stage}: arm encountered {contacts[0]['type']} contact")

    def step_checked(self, action, *, stage, bottle_geoms, grasped_bottle_geoms=(), after_step=None):
        def validate():
            self.check_contacts(
                stage=stage, bottle_geoms=bottle_geoms, grasped_bottle_geoms=grasped_bottle_geoms,
            )
            if after_step is not None:
                after_step()

        step_at_normal_speed(self.env, action, validate=validate)
