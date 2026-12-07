import logging

# prevent warnings from showing in terminal
optional_warnings = (
    "Could not import robosuite_models.",
    "Could not load the mink-based whole-body IK.",
)
logging.getLogger("robosuite_logs").addFilter(
    lambda record: not record.getMessage().startswith(optional_warnings)
)

import cv2
import robosuite as suite
from robosuite import macros # read camera image convention 
from ultralytics import YOLO

import environments  # Registers SO101Demo with robosuite.
from object_pickup import BottlePickup, CarPickup
from pick_and_place import run_pick_and_place
from vision import ObjectDetector


def show_detection(result):
    cv2.imshow("SO-101 live detection", result.plot())
    cv2.waitKey(1)


def main():
    env = suite.make(
        "SO101Demo",
        renderer="mujoco",
        bottle_count=1,
        car_count=1,
        render_camera="workspace_front",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="workspace_front",
        camera_widths=640,
        camera_heights=480,
        control_freq=20,
        ignore_done=True,
    )

    try:
        detector = ObjectDetector(
            YOLO("yolo26n.pt"),
            flip_vertical=macros.IMAGE_CONVENTION == "opengl",
        )

        def preview_frame(obs):
            result, _ = detector.predict(obs, confidence=0.10)
            show_detection(result)

        def observe(obs):
            return detector.detect(obs, env, preview=show_detection)

        env.preview_frame = preview_frame
        env.reset()

        for count, pickup_type in ((env.bottle_count, BottlePickup), (env.car_count, CarPickup)):
            if not count:
                continue
            outcome = run_pick_and_place(pickup_type(env), observe)

            for name in outcome.placed:
                print(f"Released {name}.")

            if outcome.unresolved:
                for name, reason in outcome.unresolved.items():
                    print(f"{name}: {reason}")
                return 1
        return 0
    
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
