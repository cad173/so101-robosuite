# SO-101 Pick and Place

This demo simulates an SO-101 arm in robosuite and MuJoCo. The arm uses YOLO detections from a simulated camera to locate a water bottle and a toy car, then attempts to place them in a basket, starting with the bottle.

## Run the demo

From the repository root, create a Python 3.10 virtual environment and install the dependencies. The demo opens an OpenCV window, so run it in a graphical desktop session.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The **SO-101 live detection** window shows the simulated camera feed with YOLO bounding boxes. The demo loads the bundled `yolo26n.pt` weights and reports successful releases or unresolved pickups in the terminal.

## Project layout

| Path | Role |
| --- | --- |
| [`main.py`](main.py) | Configures and runs the demo. |
| [`environments/so101_demo.py`](environments/so101_demo.py) | Builds the tabletop scene, camera, objects, and basket. |
| [`vision.py`](vision.py) | Detects objects and estimates their positions on the tabletop. |
| [`object_pickup.py`](object_pickup.py) | Defines bottle and car grasps and checks placement in the basket. |
| [`pick_and_place.py`](pick_and_place.py) | Selects pickup targets, manages retries, and checks arm motion. |
| [`models/`](models/) | Contains MuJoCo models and mesh assets. |
