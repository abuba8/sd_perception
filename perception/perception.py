from __future__ import annotations
from pathlib import Path
import numpy as np
from perception.config import PerceptionConfig
from perception.utils import get_device, get_logger, Stopwatch
from perception.types import BBox, Detection, Track, ScenePerception, StageTimings

_logger = get_logger(__name__)

class YoloDetector:
    """Think, typed wrapper around ultralytics. YOLOv8"""

    def __init__(self, config: PerceptionConfig) -> None:
        self.config = config
        self.device = get_device(config.device)
        self._model = self._load_model(config.model_weights)
        self.class_names: dict[int, str] = dict(self._model.names)
        _logger.info(
            "Detector ready: weights=%s device=%s classes=%d",
            config.model_weights, self.device, len(self.class_names),
        )