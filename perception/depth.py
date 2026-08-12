from __future__ import annotations
import urllib.request
from pathlib import Path
import cv2
import numpy as np
from perception.types import DepthResult
from perception.utils import get_device, get_logger

_logger = get_logger(__name__)

_WEIGHTS_URL = (
    ""
) # add the URL
_DEFAULT_CACHE = Path.home() / ".cache" / "sd_perception" / "midas_v21_small_256.pt"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT = 256

def _ensure_weights(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    _logger.info("Downloading MiDaS small weights (~85 MB) to %s", path)
    try:
        urllib.request.urlretrieve(_WEIGHTS_URL, path)
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            f"Could not download MiDaS weights from {_WEIGHTS_URL}\n"
            f"Download it manually and place it at {path}."
        ) from exc
    return path

class DepthEstimator:
    """MiDaS-small monocular depth estimator."""

    def __init__(self, device: str = "auto", weights: str | Path | None = None) -> None:
        import torch

        from perception.vendor.midas_net_custom import MidasNet_small

        self.device = get_device(device)
        weights_path = Path(weights) if weights else _DEFAULT_CACHE
        _ensure_weights(weights_path)

        model = MidasNet_small(
            None,
            features=64,
            backbone="efficientnet_lite3",
            exportable=True,
            non_negative=True,
            blocks={"expand": True},
        )
        state = torch.load(weights_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:  # pragma: no cover - should be exact
            _logger.warning("MiDaS load: %d missing, %d unexpected keys",
                            len(missing), len(unexpected))
        model.eval().to(self.device)
        self._model = model
        self._torch = torch
        _logger.info("Depth estimator ready: MiDaS-small device=%s", self.device)
