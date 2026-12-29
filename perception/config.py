"""Every knob of the perception pipeline in one place."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PerceptionConfig:
    """Runtime configuration for detection, lanes, tracking and signs."""

    device: str = "auto"
    # CPU threads per network; 0 = as many as there are idle cores, at most 4
    # (see utils.choose_cpu_threads). Set 1 when other programs keep the cores busy.
    cpu_threads: int = 0

    # Model files, relative to the repo root.
    detector_weights: str = "weights/detector.pt"
    segmentation_weights: str = "weights/segmentation.pt"
    sign_detector_weights: str = "weights/sign_detector.pt"
    sign_classifier_weights: str = "weights/sign_classifier.pt"

    # Road-user detection.
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5
    input_size: int = 640
    sign_confidence_threshold: float = 0.35

    # Stages. Each can be switched off; whatever depends on it is then absent.
    enable_detection: bool = True
    enable_tracking: bool = True
    enable_segmentation: bool = True
    enable_lanes: bool = True
    enable_signs: bool = True
    enable_traffic_lights: bool = True
    enable_free_space: bool = True
    enable_depth: bool = False

    # Run a stage on every Nth frame only. In between, tracks are predicted
    # forward and the last segmentation / signs are kept.
    detect_every: int = 1
    segment_every: int = 1
    signs_every: int = 2
    depth_every: int = 5

    # Lane backend: "learned" (segmentation network) or "classical" (Canny+Hough).
    lane_backend: str = "learned"
    lane_prob_threshold: float = 0.5
    # Correct the camera pitch online from the convergence of the lane lines.
    # Off when the mounting angle is known exactly, as in the game.
    auto_pitch: bool = False

    # Tracking.
    track_iou_threshold: float = 0.3
    track_max_age: int = 10
    track_min_hits: int = 2

    # Signs and lights must agree over this many sightings before they count.
    label_min_votes: int = 2
