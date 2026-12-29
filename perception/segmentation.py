"""Run the segmentation network on camera frames of any size.

``SegmentationModel.predict`` answers two questions about every pixel: which of
five classes is it (road, lane marking, undrivable, movable, own car), and how
likely is it lane paint. The second answer comes from a dedicated,
finer-grained head and is the one to use for finding lanes.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from perception.models.segnet import STRIDE, load_segnet
from perception.types import SegmentationResult
from perception.utils import get_device, get_logger

_logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent


def autocast_for(device: str) -> AbstractContextManager:
    """Use 16-bit floats where the hardware makes them faster, else 32-bit.

    CUDA always gains. On a CPU only chips with AMX tiles do; elsewhere bfloat16
    is emulated and slower than float32. Apple's MPS is left at float32.
    """
    if device.startswith("cuda"):
        return torch.autocast("cuda", torch.bfloat16)
    has_amx = device == "cpu" and getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
    return torch.autocast("cpu", torch.bfloat16, enabled=has_amx)


def network_size(height: int, width: int, target_width: int) -> tuple[int, int]:
    """Input ``(H, W)`` near ``target_width`` that keeps the frame's aspect ratio.

    Both sides must be multiples of the network stride; rounding changes the
    aspect ratio by a few percent, which is harmless.
    """
    scale = target_width / width
    net_h, net_w = (max(STRIDE, round(side * scale / STRIDE) * STRIDE)
                    for side in (height, width))
    return net_h, net_w


def fuse_batch_norms(model: nn.Module) -> None:
    """Fold every batch norm into the convolution before it (inference only).

    At inference BN is a fixed scale and shift per channel: ``a(Wx + b) + c`` is
    just another convolution, so the layer can disappear without any change in
    the output. Relies on SegNet applying its layers in definition order.
    """
    def replace(name: str, new: nn.Module) -> None:
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, new)

    conv_name, conv = "", None
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Conv2d):
            conv_name, conv = name, layer
        elif isinstance(layer, nn.BatchNorm2d):
            replace(conv_name, fuse_conv_bn_eval(conv, layer))
            replace(name, nn.Identity())


def resolve_weights(weights: str | Path) -> Path:
    """Find a weights file given as an absolute, cwd- or repo-relative path."""
    path = Path(weights).expanduser()
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(
            f"{weights} not found; train it with python -m training.train_segmentation")
    return path


class SegmentationModel:
    """Loads a trained network once, then segments frames."""

    def __init__(self, weights: str = "weights/segmentation.pt", device: str = "auto",
                 input_width: int = 512) -> None:
        weights = resolve_weights(weights)
        self.device = get_device(device)
        self.input_width = input_width
        model, self.metadata = load_segnet(weights)
        model.eval()
        fuse_batch_norms(model)
        self._model = model.to(self.device, memory_format=torch.channels_last)
        _logger.info("Segmentation ready: weights=%s device=%s width=%d",
                     weights, self.device, input_width)

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> SegmentationResult:
        height, width = frame_bgr.shape[:2]
        net_h, net_w = network_size(height, width, self.input_width)
        # Area averaging when shrinking: skipping pixels would break thin lines.
        shrinking = net_w < width
        small = cv2.resize(frame_bgr, (net_w, net_h),
                           interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
        rgb = torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None]
        rgb = rgb.to(self.device).contiguous(memory_format=torch.channels_last)
        with autocast_for(self.device):
            semantic, lane = self._model(rgb)
        lane_prob = torch.sigmoid(lane.float())[0, 0].cpu().numpy()
        scores = semantic.float()[0].permute(1, 2, 0).contiguous().cpu().numpy()

        # Interpolating the scores before taking the winner gives smooth class
        # borders; the winner is then enlarged without blending class ids.
        scores = cv2.resize(scores, (net_w, net_h), interpolation=cv2.INTER_LINEAR)
        class_map = scores.argmax(axis=2).astype(np.uint8)
        return SegmentationResult(
            class_map=cv2.resize(class_map, (width, height), interpolation=cv2.INTER_NEAREST),
            lane_prob=cv2.resize(lane_prob, (width, height), interpolation=cv2.INTER_LINEAR))
