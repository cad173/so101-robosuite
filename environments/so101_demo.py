"""A tabletop robosuite arena for displaying and exercising the SO-101."""

from dataclasses import dataclass
from xml.etree.ElementTree import SubElement

import numpy as np
import robots  # register model, runtime, gripper, and controller
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string


@dataclass(frozen=True)
class BasketSlot:
    destination_xy: np.ndarray
    tolerance: float
    lowering_clearance: float | None


class SO101Demo(ManipulationEnv):
    def __init__(
        self, robots="SO101", gripper_mount_roll=np.pi / 2, bottle_count=1,
        *, car_count=None, include_car=False, **kwargs,
    ):
        if robots != "SO101":
            raise ValueError("SO101Demo requires the project's SO101")
        if not np.isfinite(gripper_mount_roll):
            raise ValueError("gripper_mount_roll must be a finite angle in radians")
        if bottle_count not in (0, 1, 2):
            raise ValueError("SO101Demo supports zero, one, or two bottles")
        if car_count is None:
            car_count = int(bool(include_car))
        if car_count not in (0, 1):
            raise ValueError("SO101Demo supports zero or one toy car")
        if car_count and bottle_count == 2:
            raise ValueError("The mixed scene supports one bottle and one toy car")
        if not bottle_count and not car_count:
            raise ValueError("SO101Demo requires at least one bottle or toy car")
        self.bottle_count = bottle_count
        self.car_count = car_count
        self.include_car = bool(car_count)
        self.gripper_mount_roll = float(gripper_mount_roll)
        self.table_full_size = np.array([0.8, 0.6, 0.05])
        self.table_offset = np.array([0, 0, 0.8])  # tabletop surface height
        self.robot_base_pos = np.array([-0.2, 0, self.table_offset[2]])
        defaults = dict(use_camera_obs=False, has_offscreen_renderer=False,
                        initialization_noise=None, hard_reset=False, render_camera=None,
                        renderer_config={"cam_config": {"lookat": [-0.05, 0, 0.9],
                                         "distance": 1.35, "azimuth": 135, "elevation": -25}})
        defaults.update(kwargs)
        super().__init__(robots=robots, **defaults)

    def _load_model(self):
        super()._load_model()
        self.robots[0].set_gripper_mount_roll(self.gripper_mount_roll)
        self.robots[0].robot_model.set_base_xpos(self.robot_base_pos)
        self._add_bottle_grip_ridges()
        arena = TableArena(table_full_size=self.table_full_size,
                           table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        arena.set_camera(camera_name="agentview", pos=[0.65, -0.85, 1.4],
                         quat=[0.787, 0.480, 0.202, 0.331])
        camera_pos = np.array([0.82, 0, 1.52])
        camera_target = np.array([-0.04, 0, 0.85])
        # MuJoCo looks along camera -Z. Keep +Y in the world pointing right on screen.
        camera_right = np.array([0, 1, 0])
        camera_up = np.cross(camera_pos - camera_target, camera_right)
        SubElement(arena.worldbody, "camera", name="workspace_front", mode="fixed",
                   pos=array_to_string(camera_pos), fovy="48",
                   xyaxes=array_to_string(np.r_[camera_right, camera_up]))
        bottle_positions = (("bottle", 0.08, 0.08), ("bottle_2", 0.04, 0.16))
        self.bottles = []
        for name, x, y in bottle_positions[:self.bottle_count]:
            bottle = self._make_bottle(name)
            start = np.array([x, y, self.table_offset[2] - bottle.bottom_offset[2] + 0.002])
            bottle.get_obj().set("pos", array_to_string(start))
            self.bottles.append(bottle)
            if name == "bottle":
                self.bottle = bottle
                self.bottle_start_pos = start

        objects = self.bottles.copy()
        if self.include_car:
            self.car = self._make_car()
            car_start = [0.04, 0.16, self.table_offset[2] - self.car.bottom_offset[2] + 0.002]
            self.car.get_obj().set("pos", array_to_string(car_start))
            objects.append(self.car)

        if len(objects) == 2:
            # The wide tray fills from the far slot and releases near the floor.
            basket_size = [0.32, 0.20, 0.06]
            slot_offsets = [(-0.015, -0.041), (-0.015, 0.041)]
            lowering_clearance = 0.012
        else:
            basket_size = [0.14, 0.14, 0.06]
            slot_offsets = [(0, 0)]
            lowering_clearance = None
        self.basket_size = np.array(basket_size)
        self.basket_wall_thickness = 0.004
        half_size = self.basket_size / 2
        hx, hy, hz = half_size
        wall = self.basket_wall_thickness
        half_wall = wall / 2
        self.basket = CompositeObject(
            name="basket", total_size=half_size,
            geom_types=["box"] * 5,
            geom_sizes=[[hx, hy, half_wall],
                        [half_wall, hy, hz], [half_wall, hy, hz],
                        [hx - wall, half_wall, hz], [hx - wall, half_wall, hz]],
            geom_locations=[[0, 0, -hz + half_wall],
                            [-hx + half_wall, 0, 0], [hx - half_wall, 0, 0],
                            [0, -hy + half_wall, 0], [0, hy - half_wall, 0]],
            geom_names=["floor", "wall_back", "wall_front", "wall_right", "wall_left"],
            locations_relative_to_center=True, joints=None,
            rgba=[0.95, 0.45, 0.08, 1], geom_frictions=[[0.8, 0.005, 0.0001]] * 5,
        )
        # The arm faces +X at reset, so -Y is to its right.
        self.basket_pos = np.array([0.04, -0.18, self.table_offset[2] + hz])
        self.basket_slots = tuple(
            BasketSlot(self.basket_pos[:2] + offset, tolerance=0.009, lowering_clearance=lowering_clearance)
            for offset in slot_offsets
        )
        self.basket.get_obj().set("pos", array_to_string(self.basket_pos))
        self.model = ManipulationTask(mujoco_arena=arena,
                                      mujoco_robots=[self.robots[0].robot_model],
                                      mujoco_objects=[*objects, self.basket])

    @staticmethod
    def _make_car():
        # The raised cabin leaves room for the jaws to open above the chassis.
        center_z = 0.0085
        wheel_quat = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
        wheel_positions = [[x, y, -0.006] for x in (-0.013, 0.013) for y in (-0.019, 0.019)]
        chassis_and_cabin = [[0, 0, -0.002], [0, -0.004, 0.021]]
        body_color = [0.85, 0.08, 0.10, 1]
        glass_color = [0.07, 0.20, 0.30, 1]
        car = CompositeObject(
            name="car", total_size=[0.016, 0.033, 0.0245],
            geom_types=["box", "box"] + ["cylinder"] * 4,
            geom_sizes=[[0.013, 0.033, 0.004], [0.007, 0.010, 0.012]] + [[0.010, 0.003]] * 4,
            geom_locations=[[x, y, z - center_z] for x, y, z in chassis_and_cabin + wheel_positions],
            geom_quats=[None, None] + [wheel_quat] * 4,
            geom_names=["chassis", "cabin", "left_rear", "left_front", "right_rear", "right_front"],
            geom_rgbas=[body_color, glass_color] + [[0.05, 0.05, 0.07, 1]] * 4,
            locations_relative_to_center=True, density=140,
            geom_frictions=[[0.8, 0.005, 0.0001], [1.6, 0.006, 0.0001]] + [[0.8, 0.005, 0.0001]] * 4,
        )
        visuals = [
            ("hood", [0, 0.018, 0.004], [0.011, 0.013, 0.002], body_color),
            ("trunk", [0, -0.023, 0.004], [0.011, 0.009, 0.002], body_color),
            ("window_base", [0, -0.004, 0.006], [0.006, 0.012, 0.004], glass_color),
            ("roof", [0, -0.004, 0.032], [0.0072, 0.0102, 0.001], body_color),
            ("grille", [0, 0.033, -0.001], [0.005, 0.0005, 0.002], [0.13, 0.14, 0.16, 1]),
            ("left_headlight", [-0.009, 0.033, 0], [0.0025, 0.0005, 0.0015], [1, 0.94, 0.72, 1]),
            ("right_headlight", [0.009, 0.033, 0], [0.0025, 0.0005, 0.0015], [1, 0.94, 0.72, 1]),
        ]
        root = car.get_obj()
        for name, (x, y, z), size, color in visuals:
            SubElement(root, "geom", name=car.correct_naming(name), type="box",
                       pos=array_to_string([x, y, z - center_z]), size=array_to_string(size),
                       rgba=array_to_string(color), group="1", contype="0", conaffinity="0", mass="0")
        for index, (x, y, z) in enumerate(wheel_positions):
            SubElement(root, "geom", name=car.correct_naming(f"hub_{index}"), type="cylinder",
                       pos=array_to_string([x + np.copysign(0.003, x), y, z - center_z]),
                       size="0.006 0.0005", quat=array_to_string(wheel_quat), rgba="0.65 0.68 0.72 1",
                       group="1", contype="0", conaffinity="0", mass="0")
        return car

    @staticmethod
    def _make_bottle(name):
        # Empty 10.4 cm water bottle with a straight, 16 mm-wide neck.
        return CompositeObject(
            name=name, total_size=[0.018, 0.018, 0.052],
            geom_types=["cylinder"] * 4,
            geom_sizes=[[0.018, 0.032], [0.014, 0.004],
                        [0.008, 0.013], [0.013, 0.003]],
            geom_locations=[[0, 0, -0.020], [0, 0, 0.016],
                            [0, 0, 0.033], [0, 0, 0.049]],
            geom_names=["body", "shoulder", "neck", "cap"],
            geom_rgbas=[[0.55, 0.78, 0.9, 1]] * 3 + [[0.07, 0.28, 0.65, 1]],
            locations_relative_to_center=True, density=160, solref=(0.01, 1.0),
            geom_frictions=[[0.8, 0.005, 0.0001]] * 4,
        )

    def _add_bottle_grip_ridges(self):
        # Separate collision boxes create a channel at each jaw's bottle contact area.
        worldbody = self.robots[0].robot_model.worldbody
        gripper = self.robots[0].gripper["right"]
        ridges = (
            ("left_finger", "fixed", "0.002 0.006 0.002",
             ("-0.008 -0.001 -0.101", "-0.008 -0.001 -0.085")),
            ("right_finger", "moving", "0.002 0.002 0.005",
             ("-0.008 -0.082 0.019", "-0.008 -0.069 0.019")),
        )
        for finger, jaw, size, positions in ridges:
            geom_name, = gripper.important_geoms[finger]
            body = worldbody.find(f".//geom[@name='{geom_name}']/..")
            for ridge, pos in zip(("tip", "inner"), positions):
                SubElement(body, "geom", name=f"{gripper.naming_prefix}{jaw}_jaw_{ridge}_ridge",
                           type="box", pos=pos, size=size, mass="0", group="0")

    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        return False
