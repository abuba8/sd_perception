from __future__ import annotations
from dataclasses import dataclass, field

DEFAULT_DRIVING_CLASSES: tuple[int, ...] = (0, 1, 2, 3, 5, 7, 9, 11)

@dataclass
class PerceptionConfig:
    """Runtime configuration for detection, tracking and visualization."""
    device: str = "auto"

    # model
    model_weights: str = "yolov8n.pt"
    input_size: str = 640

    # detection threshold
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    keep_class_ids: tuple[int, ...] | None = DEFAULT_DRIVING_CLASSES

    # tracking
    enable_tracking: bool = True
    track_iou_threshold: float = 0.3
    track_max_age: int = 20
    track_min_hits: int = 2

    # perception layers to run
    enable_depth: bool = False
    enable_lanes: bool = False
    enable_signs: bool = False
    enable_free_space: bool = False

    # lane backend: "classical" vs "custom" (deep learning weights)
    lane_backend: str = "classical"
    lane_weights: str | None = None

    # visualization
    draw_hud: bool = True
    hud_fps_smoothing: int = 30