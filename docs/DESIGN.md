# Design

Goal: a vision-only self-driving stack. Models fine-tuned on **real** images
detect lanes, road users, signs and semantics; they are tested on unseen real
video; then a controller uses their output, and nothing else but a speedometer,
to drive a car in a 3D browser game.

    frame -> perception (models -> geometry) -> ScenePerception
                                                     |
                       EgoState (speed) -> control -> ControlCommand -> game

## Decisions
- **Game**: own Three.js game in `sim/`. Alternatives: slowroads.io-type web
  games (closed, no speed, no lockstep, keyboard only) and CARLA (needs a GPU
  and 20 GB). Own game gives lockstep, telemetry and ground truth for scoring.
- **Honesty rule**: the controller sees pixels + speed only. Ground truth from
  the game goes to the scorer, never to perception or control. Models are never
  trained on game images.
- **Transport**: browser <-> Python over one WebSocket, for both lockstep
  (sim waits for a command; deterministic, works on slow CPUs) and realtime.
- **Four networks**: YOLO11n road users (KITTI), YOLO11n signs (GTSDB, one
  class), sign classifier (GTSRB, 43 classes), shared-encoder segmentation with
  a 5-class semantic head and a lane-marking head (comma10k).
- **Distance** from ground-plane geometry, not a depth net. MiDaS is optional.

## Interfaces
```python
# perception/detector.py
class RoadUserDetector:
    def __init__(self, weights="weights/detector.pt", device="auto", conf=0.35, iou=0.5, imgsz=640): ...
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]     # names from types.py CLASS_*

# perception/signs.py
class SignPerception:
    def __init__(self, detector_weights="weights/sign_detector.pt",
                 classifier_weights="weights/sign_classifier.pt", device="auto", conf=0.35): ...
    def detect(self, frame_bgr) -> list[TrafficSign]
def classify_light_state(frame_bgr, bbox) -> tuple[str, float]     # (state, confidence)

# perception/segmentation.py
class SegmentationModel:
    def __init__(self, weights="weights/segmentation.pt", device="auto"): ...
    def predict(self, frame_bgr) -> SegmentationResult

# perception/geometry.py
@dataclass(frozen=True)
class CameraModel:
    width: int; height: int; fx: float; fy: float; cx: float; cy: float
    height_m: float; pitch_rad: float     # + = camera looks down
    @classmethod
    def from_yaml(cls, path) -> "CameraModel"
    def scaled(self, width, height) -> "CameraModel"
    def pixel_to_ground(self, uv: np.ndarray) -> np.ndarray   # (N,2)->(N,2) vehicle x,y; nan above horizon
    def ground_to_pixel(self, xy: np.ndarray) -> np.ndarray   # (N,2)->(N,2); nan behind camera
    def object_distance(self, bbox, real_height_m=None) -> tuple[float, float]  # (x, y)

# perception/pipeline.py
class PerceptionPipeline:
    def __init__(self, config: PerceptionConfig, camera: CameraModel): ...
    def process(self, frame_bgr, timestamp_s: float) -> ScenePerception

# perception/visualize.py
def draw_scene(frame_bgr, scene, command: ControlCommand | None = None) -> np.ndarray

# control/controller.py
class DrivingController:
    def __init__(self, config: ControlConfig | None = None): ...
    def reset(self) -> None
    def step(self, scene: ScenePerception, ego: EgoState) -> ControlCommand

# sim/bridge.py
class SimBridge:                      # serves sim/web over HTTP and /ws
    def __init__(self, host="127.0.0.1", port=8765, lockstep=True, scenario="town",
                 dt=0.1, headless=True, launch_browser=True, seed=0): ...
    def reset(self, scenario=None, seed=None) -> Observation
    def step(self, command: ControlCommand) -> Observation
    def close(self) -> None           # also a context manager
@dataclass
class Observation:
    frame_bgr: np.ndarray             # 640x480
    ego: EgoState
    gt: dict                          # SCORING ONLY
    done: bool
```

## Sim camera
640x480, horizontal FOV 65 deg (fx = fy = 502.3), 1.22 m above ground, pitch
0: the same geometry as the comma10k cameras, so the networks see familiar
perspective. `configs/cameras/sim.yaml` is the single source of truth.

## Vehicle
Wheelbase 2.7 m, max road-wheel angle 0.5 rad at |steer| = 1, camera 1.5 m
ahead of the rear axle. Max accel 3 m/s^2, max brake 8 m/s^2.

## Ground truth dict from the sim (scoring only)
`lateral_offset_m` (car from lane centre, + = left), `heading_error_rad`,
`curvature`, `lane_width_m`, `collision` (bool), `lead_distance_m` (or null),
`next_stop_line_m` (or null), `next_stop_kind` ("stop_sign"/"light"/null),
`light_state`, `speed_limit_kmh`, `route_progress_m`, `route_length_m`.
