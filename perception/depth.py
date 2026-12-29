"""Optional monocular depth with MiDaS-small, run through ONNX Runtime.

Not used for driving. MiDaS predicts *relative inverse* depth: it knows the van
is nearer than the tree, not that it is 18 m away, and the unknown scale changes
from frame to frame. Distances in this project come from the ground plane
(``geometry.py``) instead. The map is still instructive to look at.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from perception.types import DepthResult
from perception.utils import get_logger

_logger = get_logger(__name__)

_WEIGHTS_URL = "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx"
_DEFAULT_CACHE = Path.home() / ".cache" / "sd_perception" / "midas_v21_small_256.onnx"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT = 256


def _ensure_weights(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    _logger.info("Downloading MiDaS small weights (~65 MB) to %s", path)
    partial = path.with_suffix(".part")  # an interrupted download must not look complete
    try:
        urllib.request.urlretrieve(_WEIGHTS_URL, partial)
    except OSError as exc:
        raise RuntimeError(
            f"Could not download MiDaS weights from {_WEIGHTS_URL}\n"
            f"Download it manually and place it at {path}."
        ) from exc
    return partial.replace(path)


class DepthEstimator:
    """MiDaS-small monocular depth estimator (CPU)."""

    def __init__(self, weights: str | Path | None = None, threads: int = 0) -> None:
        import onnxruntime

        path = _ensure_weights(Path(weights) if weights else _DEFAULT_CACHE)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads  # 0 = let the runtime decide
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        _logger.info("Depth estimator ready: MiDaS-small (onnxruntime)")

    def predict(self, frame_bgr: np.ndarray) -> DepthResult:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (_INPUT, _INPUT), interpolation=cv2.INTER_AREA)
        tensor = ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        inverse_depth = self._session.run(None, {self._input_name: tensor})[0].squeeze()
        resized = cv2.resize(inverse_depth.astype(np.float32), (width, height),
                             interpolation=cv2.INTER_CUBIC)
        return DepthResult(relative_depth=resized, height=height, width=width)
