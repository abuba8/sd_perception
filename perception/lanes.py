from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from perception.types import Lane
from perception.utils import get_logger

_logger = get_logger(__name__)

class ClassicalLaneDetector:
    """OpenCV Hough-based lane-line detector."""

    def __init__(
        self,
        canny_low: int = 60,
        canny_high: int = 150,
        hough_threshold: int = 40,
        min_line_len: int = 40,
        max_line_gap: int = 120,
        roi_top_ratio: float = 0.60,
        min_abs_slope: float = 0.5,
    ) -> None:
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_threshold = hough_threshold
        self.min_line_len = min_line_len
        self.max_line_gap = max_line_gap
        self.roi_top_ratio = roi_top_ratio
        self.min_abs_slope = min_abs_slope



class CustomLaneDetector:
    """Load user-supplied lane weights.

    This default implementation supports an Ultralytics segmentation/detection
    model whose masks or boxes represent lanes. Adapt ``detect`` to your model's
    output format if it differs.
    """

    def __init__(self, weights: str | Path, device: str = "auto") -> None:
        from perception.utils import get_device

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(f"Lane weights not found: {weights}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError("ultralytics is required for --lane-weights models.") from exc
        self.device = get_device(device)
        self._model = YOLO(str(weights))
        _logger.info("Custom lane model loaded: %s device=%s", weights.name, self.device)
