"""Structured data types shared by every stage of the self-driving stack.

These dataclasses are the *contract* between stages. Perception modules fill
in a ``ScenePerception``; the controller reads one and returns a
``ControlCommand``. Nothing here draws, loads models, or talks to the game.

Coordinate frames
-----------------
Image frame    pixels, origin top-left, x right, y down.
Vehicle frame  metres, origin on the ground directly below the camera,
               ``x`` forward, ``y`` LEFT. Angles are counter-clockwise, so a
               positive heading / curvature / steer always means "to the left".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels

# Canonical road-user class names produced by the detector.
CLASS_CAR = "car"
CLASS_TRUCK = "truck"            # trucks, buses, trams: anything big
CLASS_PEDESTRIAN = "pedestrian"
CLASS_CYCLIST = "cyclist"
CLASS_TRAFFIC_LIGHT = "traffic_light"
ROAD_USER_CLASSES = (CLASS_CAR, CLASS_TRUCK, CLASS_PEDESTRIAN, CLASS_CYCLIST)

# Semantic segmentation class ids (comma10k order).
SEG_ROAD = 0
SEG_LANE = 1
SEG_UNDRIVABLE = 2
SEG_MOVABLE = 3
SEG_EGO = 4
SEG_CLASS_NAMES = ("road", "lane_marking", "undrivable", "movable", "ego_car")


@dataclass(frozen=True)
class Detection:
    """A single 2D object detection in image space."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BBox

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


@dataclass
class Track:
    """A detection associated with a persistent identity across frames."""

    track_id: int
    detection: Detection
    hits: int = 1                 # times matched to a detection
    time_since_update: int = 0    # frames since last match
    center_history: list[tuple[float, float]] = field(default_factory=list)
    # Filled by geometry (ground-plane projection of the box's bottom edge).
    distance_m: float | None = None        # forward distance, vehicle frame x
    lateral_m: float | None = None         # vehicle frame y, + = left
    rel_speed_mps: float | None = None     # d(distance)/dt; negative = closing

    @property
    def bbox(self) -> BBox:
        return self.detection.bbox

    @property
    def class_name(self) -> str:
        return self.detection.class_name


@dataclass
class Lane:
    """A single detected lane boundary."""

    points: list[tuple[int, int]]          # image pixels, ordered bottom -> top
    side: str = "unknown"                  # "left", "right", or "unknown"
    confidence: float = 0.0
    # y = c0 + c1*x + c2*x^2 in the vehicle frame (metres), if projected.
    coeffs: tuple[float, float, float] | None = None


@dataclass
class EgoLane:
    """The lane we are driving in, in metres. This is what steering consumes.

    Centreline: y(x) = c0 + c1*x + c2*x^2, vehicle frame (y left).
    c0 = lateral offset of the lane centre from the car (+ = centre is left)
    c1 ~ heading error, 2*c2 ~ curvature.
    """

    coeffs: tuple[float, float, float]
    width_m: float
    confidence: float                      # 0..1
    x_min_m: float = 3.0                   # range over which the fit has support
    x_max_m: float = 30.0
    source: str = "lanes"                  # "lanes", "single_lane", "road", "memory"

    def y_at(self, x: float) -> float:
        c0, c1, c2 = self.coeffs
        return c0 + c1 * x + c2 * x * x


@dataclass
class SegmentationResult:
    """Output of the multi-task segmentation network at input-image size."""

    class_map: np.ndarray                  # (H, W) uint8 of SEG_* ids
    lane_prob: np.ndarray                  # (H, W) float32 in 0..1


@dataclass(frozen=True)
class TrafficSign:
    """A detected and classified traffic sign."""

    kind: str                              # "stop", "yield", "speed_limit", "other"
    label: str                             # human-readable GTSRB class name
    confidence: float                      # detector conf * classifier conf
    bbox: BBox
    speed_limit_kmh: int | None = None     # only when kind == "speed_limit"
    distance_m: float | None = None
    # Time of the frame in which this was really seen. Results are repeated on
    # frames where the sign networks rest; the controller must count each
    # sighting once, and add the distance driven since.
    seen_at_s: float | None = None


@dataclass(frozen=True)
class TrafficLight:
    """A detected traffic light and its state."""

    state: str                             # "red", "yellow", "green", "unknown"
    confidence: float
    bbox: BBox
    distance_m: float | None = None
    seen_at_s: float | None = None         # as in TrafficSign


@dataclass
class DepthResult:
    """Monocular depth: float32 map, larger = nearer. Relative, not metric."""

    relative_depth: np.ndarray             # (H, W) float32
    height: int
    width: int


@dataclass
class FreeSpace:
    """Per-column drivable corridor.

    ``profile[x]`` is the highest row (smallest y) reachable from the bottom of
    column x without leaving drivable pixels; ``image_height`` = nothing free.
    """

    profile: list[int]                     # length == image_width
    coverage: float                        # fraction of columns with free space
    distance_ahead_m: float | None = None  # free distance straight ahead
    on_road: bool = True                   # the ground just in front of us is road
    left_of_lane_m: float = 0.0            # width of the road beyond our lane's borders
    right_of_lane_m: float = 0.0


@dataclass(frozen=True)
class StageTimings:
    """Per-stage latency (ms) for one frame."""

    detection_ms: float = 0.0
    signs_ms: float = 0.0
    segmentation_ms: float = 0.0
    geometry_ms: float = 0.0
    depth_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (self.detection_ms + self.signs_ms + self.segmentation_ms
                + self.geometry_ms + self.depth_ms)

    @property
    def fps(self) -> float:
        return 1000.0 / self.total_ms if self.total_ms > 0 else 0.0


@dataclass
class ScenePerception:
    """Complete perception result for one frame: the controller's only view."""

    image_width: int
    image_height: int
    detections: list[Detection] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    lanes: list[Lane] = field(default_factory=list)
    ego_lane: EgoLane | None = None
    segmentation: SegmentationResult | None = None
    signs: list[TrafficSign] = field(default_factory=list)
    traffic_lights: list[TrafficLight] = field(default_factory=list)
    free_space: FreeSpace | None = None
    depth: DepthResult | None = None
    timings: StageTimings | None = None
    device: str = "cpu"
    frame_index: int = 0
    timestamp_s: float = 0.0

    @property
    def num_objects(self) -> int:
        return len(self.detections)

    def counts_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts


@dataclass(frozen=True)
class EgoState:
    """What the car knows about itself (a speedometer, nothing more)."""

    speed_mps: float
    timestamp_s: float = 0.0


@dataclass(frozen=True)
class ControlCommand:
    """Actuator command. steer: -1 (full right) .. +1 (full left)."""

    steer: float = 0.0
    throttle: float = 0.0                  # 0..1
    brake: float = 0.0                     # 0..1
    # Explanation for the HUD / logs; never used by the car.
    mode: str = "cruise"                   # cruise|follow|stopping|stopped|emergency|lost
    target_speed_mps: float = 0.0
    reason: str = ""
    # While a human drives: what they should do before the autopilot can take
    # over (control/takeover.py). "" = it can.
    wait: str = ""
