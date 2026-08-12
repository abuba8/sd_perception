"""Structured data types for the perception system.

These dataclasses are the contract between stages: the detector produces
``Detection``s, the tracker produces ``Track``s, and a whole frame becomes a
``ScenePerception``. Using dataclasses instead of loose dicts keeps everything
readable and easy to test. Nothing here does any drawing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels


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

    @property
    def bbox(self) -> BBox:
        return self.detection.bbox

    @property
    def class_name(self) -> str:
        return self.detection.class_name


@dataclass
class Lane:
    """A single detected lane boundary as a polyline in image pixels."""

    points: list[tuple[int, int]]          # ordered (x, y), bottom -> top
    side: str = "unknown"                  # "left", "right", or "unknown"
    confidence: float = 0.0


@dataclass
class DepthResult:
    """Monocular depth output.

    ``relative_depth`` is a float32 map, larger = nearer (MiDaS inverse-depth
    convention). It is *relative*, not metric — no absolute distances.
    """

    relative_depth: "object"               # np.ndarray (H, W) float32
    height: int
    width: int


@dataclass(frozen=True)
class SignText:
    """Text read from a detected traffic sign region."""

    text: str
    confidence: float
    bbox: BBox


@dataclass
class FreeSpace:
    """A drivable-corridor estimate: per-column nearest safe row.

    ``profile[x]`` is the y (row) below which the column is considered free
    space in front of the ego vehicle. Higher y = closer to the car.
    """

    profile: list[int]                     # length == image_width
    coverage: float                        # fraction of width with free space


@dataclass(frozen=True)
class StageTimings:
    """Per-stage latency (ms) for one frame."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms

    @property
    def fps(self) -> float:
        total_s = self.total_ms / 1000.0
        return 1.0 / total_s if total_s > 0 else 0.0


@dataclass
class ScenePerception:
    """Complete perception result for a single frame.

    This is the object downstream code should consume. It is free of any
    drawing/rendering concerns.
    """

    image_width: int
    image_height: int
    detections: list[Detection] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    lanes: list[Lane] = field(default_factory=list)
    depth: DepthResult | None = None
    signs: list[SignText] = field(default_factory=list)
    free_space: FreeSpace | None = None
    timings: StageTimings | None = None
    device: str = "cpu"
    frame_index: int = 0

    @property
    def num_objects(self) -> int:
        return len(self.detections)

    @property
    def scene_confidence(self) -> float:
        """Mean detection confidence; 0.0 when nothing is detected."""
        if not self.detections:
            return 0.0
        return sum(d.confidence for d in self.detections) / len(self.detections)

    def counts_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts