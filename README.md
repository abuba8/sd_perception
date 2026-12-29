# sd_perception

A small self-driving stack that works from one camera. Four neural networks,
fine-tuned on **real photographs**, find lanes, road users, signs and traffic
lights. A controller uses their output and a speedometer, nothing else, to drive
a car in a 3D browser game.

![The game seen by the dashcam, and the player's view](reports/sim_sample.jpg)

Notes on each part are in [`docs/notes/`](docs/notes).

## Run it

Needs Python 3.10+ (developed on 3.12) and Google Chrome.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/drive.py --scenario town       # opens the game; the networks drive
python scripts/drive.py --scenario town --lockstep     # slow computer: the game waits
python scripts/serve_demo.py                  # keeps the demo ready at http://127.0.0.1:8765/
python -m sim.tools.build_web_pilot           # networks and code for a page without Python, see below
python -m sim.play                            # drive it yourself (WASD)
python scripts/run_video.py --input my.mp4 --camera configs/cameras/udacity.yaml --output outputs/my.mp4
python -m pytest -q
```

While you drive, the autopilot watches, so it knows the speed limit when you hand over. It only
takes over from inside a proper lane; anywhere else it says where to steer first.

In the game: `M` autopilot on/off, `R` restart, `C` camera, `1`-`4` choose a road.
Scenarios: `town`, `highway`, `curves`, `empty`.

The game also drives itself without any Python installed: `build_web_pilot` (needs
`pip install onnx onnxscript`) writes `sim/web/autopilot/`; put `sim/web/` on any static web
host and open `index.html?offline`. The same pipeline and controller then run in the browser
through Pyodide, the networks through ONNX Runtime on WebGPU (without it: in slow motion).

For your own video, copy a file in `configs/cameras/` and enter your camera's focal
length and mounting height. Distances are only as good as those two numbers.

## How it fits together

```
frame ─► segmentation ─► lane in metres, free space ─┐
      ─► road-user detector ─► tracker, light colour ─┼─► ScenePerception ─► controller ─► steer, gas, brake
      ─► sign detector ─► sign classifier ─► voting ──┘                          ▲
                                                                             speedometer
```

| Folder | What |
|---|---|
| `perception/` | networks, camera geometry, lane fit, tracking, drawing |
| `control/` | steering, speed, traffic rules, emergency braking, scoring |
| `sim/` | the Three.js game and its Python bridge |
| `training/` | dataset scripts, training and evaluation for each network |
| `scripts/` | command-line programs |
| `reports/` | measured results, including what does not work |
| `weights/` | the trained networks |

## Results

Details and weaknesses: [`reports/`](reports).
The networks were trained on two CPU cores in a few hours, so there is room to improve
them on a GPU.

| On held-out real images | Result |
|---|---|
| Lane markings (comma10k, 500 frames) | F1 0.912 |
| Semantic segmentation (same frames) | mean IoU 0.802 |
| Road users (KITTI, 3,297 images) | AP50 0.447 (stock YOLO11n: 0.343) |
| Sign detection (GTSDB, 190 signs) | mAP50 0.848 |
| Sign reading (GTSRB official test, 12,630 crops) | 98.7 % |

| Driving the game from pixels (4 roads, 2 unseen seeds, lockstep) | Result |
|---|---|
| Routes finished | 8 of 8 |
| Collisions, stop signs run, red lights run, needless emergency brakes | 0 |
| Sideways error, RMS | 0.01 to 0.06 m |

Eight runs are few: this shows that it works, not how often it fails.

## Limits

This is a learning project. Never connect it to a real vehicle. It has one lane, flat
roads, no turns at junctions, a top speed of about 55 km/h, and it misses many far
pedestrians.

## Data and licences

Nothing here has been given a licence by the owner yet. Before you publish or sell
anything built on it, note:

- **Ultralytics YOLO** (code and pretrained weights): AGPL-3.0.
- **KITTI**: non-commercial use only. `weights/detector.pt` was trained on it.
- **comma10k**: MIT. **GTSRB, GTSDB, Pascal VOC**: public research datasets; check their
  own terms.
- **3D models and fonts**: see [`sim/web/assets/CREDITS.md`](sim/web/assets/CREDITS.md).
