"""Detect items and project their grasping estimates onto the tabletop."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObjectDetection:
    confidence: float
    footprint_world: np.ndarray
    label: str


def pixel_to_world(sim, u, v, width, height, plane_z_world):
    camera_id = sim.model.camera_name2id("workspace_front")
    fovy = np.deg2rad(sim.model.cam_fovy[camera_id])
    focal_pixels = height / (2 * np.tan(fovy / 2))
    ray_camera = [ (u - width / 2) / focal_pixels, (height / 2 - v) / focal_pixels, -1 ]
    origin = sim.data.cam_xpos[camera_id]
    ray = sim.data.cam_xmat[camera_id].reshape(3, 3) @ ray_camera
    distance = (plane_z_world - origin[2]) / ray[2]

    return origin + distance * ray


def pixel_to_base(sim, u, v, width, height, plane_z_world):
    point = pixel_to_world(sim, u, v, width, height, plane_z_world)
    base = sim.data.body("robot0_base")
    return base.xmat.reshape(3, 3).T @ (point - base.xpos)


class ObjectDetector:
    def __init__(self, yolo, *, flip_vertical):
        self.yolo = yolo
        self.flip_vertical = flip_vertical
        self.class_ids = [class_id for class_id, name in yolo.names.items() if name in {"car", "bottle"}]

    def predict(self, obs, *, confidence=0.50):
        image = obs["workspace_front_image"]
        if self.flip_vertical:
            # reverse order of image rows
            image = image[::-1]
        result = self.yolo.predict(
            # reverse from RGB to BGR
            source=image[:, :, ::-1],
            classes=self.class_ids,
            conf=confidence,
            verbose=False,
        )[0]
        return result, image.shape[:2]

    def detect(self, obs, env, *, preview=None):
        result, (height, width) = self.predict(obs, confidence=0.10)
        if preview is not None:
            preview(result)

        detections = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            label = result.names[class_id]
            confidence = box.conf.item()
            if box.cls.item() not in self.class_ids or not 0.10 <= confidence <= 1.0:
                continue
            left, top, right, bottom = box.xyxy[0].tolist()

            u = (left + right) / 2
            table_z = env.table_offset[2]
            if label == "car":
                # Project the center of the car box at the height of its visible body.
                v = (top + bottom) / 2
                footprint = pixel_to_world(env.sim, u, v, width, height, table_z + 0.020)
                footprint[2] = table_z
            else:
                v = bottom - 0.25 * (bottom - top)
                footprint = pixel_to_world(env.sim, u, v, width, height, table_z)
            detections.append(ObjectDetection(confidence, footprint, label))

        return detections

    
