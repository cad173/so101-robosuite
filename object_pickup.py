"""Object-specific grasping, transport, and placement checks."""

from itertools import combinations

import mujoco
import numpy as np

from pick_and_place import ArmMotion, MotionError, PickupAttempt, step_at_normal_speed


class ObjectPickup:
    def __init__(self, env, objects):
        self.env = env
        self.motion = ArmMotion(env)
        self.model = self.motion.model
        self.live = self.motion.live
        self.home = env.robots[0].robot_model.init_qpos
        self.objects = {obj.name: obj for obj in objects}
        self.geoms = {
            name: {self.model.geom(geom).id for geom in obj.contact_geoms}
            for name, obj in self.objects.items()
        }
        self.all_object_geoms = set().union(*self.geoms.values())
        self.basket_geoms = {self.model.geom(name).id for name in env.basket.contact_geoms}
        self.floor_id = self.model.geom(env.basket.correct_naming("floor")).id
        self.rim_z = env.basket_pos[2] + env.basket_size[2] / 2
        floor_top_z = self.live.geom_xpos[self.floor_id, 2] + self.model.geom_size[self.floor_id, 2]
        bottle_height = 0.104
        carry_margin = 0.02
        self.clearance_z = floor_top_z + bottle_height + carry_margin

    def prepare(self):
        hold = np.r_[self.home, 1.0]
        for _ in range(40):
            step_at_normal_speed(self.env, hold)

        return tuple(self.objects)

    def object_position(self, name):
        return self.live.body(self.objects[name].root_body).xpos[:2].copy()

    def observe_targets(self, detect):
        hold = np.r_[self.motion.angles, 1.0]
        obs, _, _, _ = self.env.step(hold)

        return {
            detection.label: detection
            for detection in detect(obs)
            if detection.label in self.objects
        }

    def attempt(self, name, footprint_world, placed):
        """Try a pickup and return the arm to its viewing pose."""
        failure = None
        try:
            self.place(name, footprint_world)
        except MotionError as exc:
            failure = str(exc)

        try:
            if failure is None:
                self.release(name)
            else:
                self.recover(name)
            self.retreat()
        except MotionError as exc:
            return PickupAttempt(placed, f"pickup halted {exc}", halted=True)

        if failure is not None:
            return PickupAttempt(placed, failure)
        return PickupAttempt((*placed, name))

    def wait_for_placement(self, name, placed):
        excepted = (*placed, name)
        candidates = ( *excepted, *(other for other in self.objects if other not in excepted) )
        hold = np.r_[self.motion.angles, 1.0]

        # give object time to settlne in basket (avoid false report)
        for _ in range(self.env.control_freq):
            confirmed = self._verified_placements(candidates)
            if name in confirmed and all(
                other in confirmed or not self._inside_basket_xy(self.object_position(other))
                for other in placed
            ):
                return confirmed
            self.motion.step_checked(hold, stage="Placement settling", bottle_geoms=self.all_object_geoms)

        return self._verified_placements(candidates)

    def _verified_placements(self, candidates):
        supported = set()
        while len(supported) < len(candidates):
            newly_supported = {
                name for name in candidates
                if name not in supported and self.is_placed(name, supported)
            }
            if not newly_supported:
                break
            supported.update(newly_supported)
        return tuple(name for name in candidates if name in supported)

    def _inside_basket_xy(self, xy):
        return not np.any( np.abs(xy - self.env.basket_pos[:2]) > self.env.basket_size[:2] / 2 )

    def place(self, name, footprint_world):
        pregrasp, approach = self._grasp_targets(name, footprint_world)
        self._grasp(name, pregrasp, approach)
        self._lift(name)
        self._transfer(name)

    def _grasp_targets(self, name, footprint_world):
        """Return the world-space pregrasp and approach points for an object."""
        raise NotImplementedError("Pickup subclasses must provide grasp targets")

    def _grasp(self, name, pregrasp, approach):
        stages = (("Pregrasp", pregrasp, 0.04), ("Approach", approach, 0.01))
        for stage, target, max_step in stages:
            goal, _ = self.motion.move_to(
                target, solve=self.motion.solve_open, stage=stage, gripper_aperture=1.0,
                max_step_radians=max_step, settle_steps=40, bottle_geoms=self.all_object_geoms,
            )

        other_object_geoms = self.all_object_geoms - self.geoms[name]
        for aperture in np.linspace(1.0, -1.0, 40):
            self.motion.step_checked(
                np.r_[goal, aperture], stage="Closing", bottle_geoms=other_object_geoms,
            )

    def _lift(self, name):
        mujoco.mj_forward(self.model, self.live)
        target = self.motion.grasp_center.xpos.copy()
        target[2] += max(0.0, self.clearance_z + 0.005 - self._object_bottom(name))
        self._carry_to(name, target, stage="Pickup")

        if self._object_bottom(name) <= self.clearance_z:
            raise MotionError("Pickup: object did not reach the carry clearance")

    def _transfer(self, name):
        mujoco.mj_forward(self.model, self.live)
        if self._object_bottom(name) <= self.clearance_z:
            raise MotionError("Basket transfer: object has not reached the carry clearance")

        destination_xy = self.env.basket_pos[:2]
        tolerance = 0.009
        object_body = self.live.body(self.objects[name].root_body)
        offset = destination_xy - object_body.xpos[:2]
        # Correct once if the object shifts in the gripper during the transfer.
        for stage in ("Basket transfer", "Center object"):
            target = self.motion.grasp_center.xpos.copy()
            target[:2] += offset
            self._carry_to(name, target, stage=stage, minimum_bottle_z=self.clearance_z)
            offset = destination_xy - object_body.xpos[:2]
            if np.all(np.abs(offset) <= tolerance):
                error_mm = np.linalg.norm(offset) * 1000
                print(f"Transfer complete. {name} is {error_mm:.1f} mm from the basket center.")
                return
        raise MotionError("Object did not reach the center of the basket opening")

    def _lower(self, name, clearance):
        floor_top = self.live.geom_xpos[self.floor_id, 2] + self.model.geom_size[self.floor_id, 2]
        drop_distance = self._object_bottom(name) - (floor_top + clearance)
        if drop_distance <= 0:
            return
        target = self.motion.grasp_center.xpos.copy()
        target[2] -= drop_distance
        self._carry_to(name, target, stage="Lower into basket")

    def _object_bottom(self, name):
        return object_bounds(self.model, self.live, self.geoms[name])[0][2]

    def _carry_to(self, name, target_world, *, stage, minimum_bottle_z=None):
        target_geoms = self.geoms[name]
        other_objects = self.all_object_geoms - target_geoms

        def check_object():
            grip_contact = False
            for contact in self.live.contact:
                if contact.dist > 0:
                    continue
                if contact.geom1 in target_geoms:
                    other_geom = contact.geom2
                elif contact.geom2 in target_geoms:
                    other_geom = contact.geom1
                else:
                    continue
                if other_geom in self.basket_geoms:
                    raise MotionError(f"{stage}: object touched the basket")
                if other_geom in other_objects:
                    raise MotionError(f"{stage}: object touched another object")
                grip_contact |= self.model.geom(other_geom).name.startswith("gripper0_right_")
            if not grip_contact:
                raise MotionError(f"{stage}: object lost contact with the gripper")
            if minimum_bottle_z is not None and self._object_bottom(name) <= minimum_bottle_z:
                raise MotionError(f"{stage}: object fell below the carry clearance")

        start = self.motion.grasp_center.xpos.copy()
        movement = target_world - start
        # Space the position targets at most 1 cm apart.
        segments = max(1, int(np.ceil(np.linalg.norm(movement) / 0.01)))
        for fraction in np.linspace(0, 1, segments + 1)[1:]:
            self.motion.move_to(
                start + fraction * movement, solve=self.motion.solve_loaded, stage=stage,
                gripper_aperture=-1.0, max_step_radians=0.005, settle_steps=8,
                bottle_geoms=other_objects, after_step=check_object,
            )

    def release(self, name):
        self._open_gripper(name, stage="Release")

    def recover(self, name):
        # A failed move may have left the arm in a forbidden contact.
        self.motion.check_contacts(
            stage="Pickup recovery", bottle_geoms=self.all_object_geoms,
            grasped_bottle_geoms=self.geoms[name],
        )
        self._open_gripper(name, stage="Pickup recovery")

    def _open_gripper(self, name, *, stage):
        release = np.r_[self.motion.angles, 1.0]
        for _ in range(2 * self.env.control_freq):
            self.motion.step_checked(
                release, stage=stage, bottle_geoms=self.all_object_geoms,
                grasped_bottle_geoms=self.geoms[name],
            )

    def retreat(self):
        self.motion.move_joints(
            self.home, stage="Viewing pose", gripper_aperture=1.0,
            max_step_radians=0.01, settle_steps=20, bottle_geoms=self.all_object_geoms,
            tolerance_radians=0.01,
        )

    def is_placed(self, name, placed):
        obj = self.objects[name]
        dof_start = self.model.joint(obj.joints[0]).dofadr[0]
        velocity = self.live.qvel[dof_start:dof_start + 6]
        if np.linalg.norm(velocity[:3]) > 0.01 or np.linalg.norm(velocity[3:]) > 0.1:
            return False

        target_geoms = self.geoms[name]
        supported_by = {self.floor_id}
        for other in placed:
            if other != name:
                supported_by.update(self.geoms[other])
        half_width = self.env.basket_size[:2] / 2 - self.env.basket_wall_thickness + 0.001
        center = self.env.basket_pos
        lower, upper = object_bounds(self.model, self.live, target_geoms)
        if np.any(lower[:2] < center[:2] - half_width) or np.any(upper[:2] > center[:2] + half_width):
            return False
        if lower[2] > self.rim_z + 0.001:
            return False
        return any(
            contact.dist <= 0 and (
                (contact.geom1 in target_geoms and contact.geom2 in supported_by)
                or (contact.geom2 in target_geoms and contact.geom1 in supported_by)
            )
            for contact in self.live.contact
        )


class BottlePickup(ObjectPickup):
    def __init__(self, env):
        super().__init__(env, env.bottles)

    def _grasp_targets(self, name, footprint_world):
        pregrasp = footprint_world.copy()
        pregrasp[2] = self.env.table_offset[2] + 0.15
        approach = pregrasp + [0, 0.007, -0.054]
        return pregrasp, approach


class CarPickup(ObjectPickup):
    def __init__(self, env):
        super().__init__(env, [env.car])
        self.all_object_geoms.update(
            self.model.geom(geom).id for bottle in env.bottles for geom in bottle.contact_geoms
        )

    def _grasp_targets(self, name, footprint_world):
        # Offset the grasp center so the jaws close around the cabin.
        approach = np.array([
            footprint_world[0] - 0.006,
            footprint_world[1] - 0.002,
            self.env.table_offset[2] + 0.048,
        ])
        pregrasp = approach + [0, 0, 0.06]
        return pregrasp, approach


def object_bounds(model, data, object_geoms):
    """Return the world-space bounding box of the object's boxes and cylinders."""
    corners = []
    for geom in object_geoms:
        center = data.geom_xpos[geom]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(rotation) @ model.geom_size[geom]
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            axis = rotation[:, 2]
            radius, half_length = model.geom_size[geom, :2]
            extent = half_length * np.abs(axis) + radius * np.sqrt(np.maximum(0, 1 - axis**2))
        else:
            raise ValueError(f"Unsupported geometry type for object bounds: {model.geom(geom).name}")
        corners.extend((center - extent, center + extent))
    return np.min(corners, axis=0), np.max(corners, axis=0)

    



    
