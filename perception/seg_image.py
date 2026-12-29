"""Pictures into and out of the segmentation network, without PyTorch.

Shared by ``perception/segmentation.py`` and by the version of the autopilot
that runs in a web browser, where there is no PyTorch.
"""

from __future__ import annotations

import cv2
import numpy as np

from perception.types import SegmentationResult

INPUT_WIDTH = 512
STRIDE = 32            # input height and width must be multiples of this


def network_size(height: int, width: int, target_width: int) -> tuple[int, int]:
    """Input ``(H, W)`` near ``target_width`` that keeps the frame's aspect ratio.

    Both sides must be multiples of the network stride; rounding changes the
    aspect ratio by a few percent, which is harmless.
    """
    scale = target_width / width
    net_h, net_w = (max(STRIDE, round(side * scale / STRIDE) * STRIDE)
                    for side in (height, width))
    return net_h, net_w


def to_network(frame_bgr: np.ndarray, target_width: int = INPUT_WIDTH) -> np.ndarray:
    """The frame as RGB bytes (H, W, 3) in the size that the network wants."""
    height, width = frame_bgr.shape[:2]
    net_h, net_w = network_size(height, width, target_width)
    # Area averaging when shrinking: skipping pixels would break thin lines.
    shrinking = net_w < width
    small = cv2.resize(frame_bgr, (net_w, net_h),
                       interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def from_network(scores: np.ndarray, lane_prob: np.ndarray, net_size: tuple[int, int],
                 frame_size: tuple[int, int]) -> SegmentationResult:
    """Class scores (h, w, classes) and lane probability (h, w) in frame size.

    Both sizes are ``(height, width)``.
    """
    net_h, net_w = net_size
    height, width = frame_size
    # Interpolating the scores before taking the winner gives smooth class
    # borders; the winner is then enlarged without blending class ids.
    scores = cv2.resize(scores, (net_w, net_h), interpolation=cv2.INTER_LINEAR)
    class_map = scores.argmax(axis=2).astype(np.uint8)
    return SegmentationResult(
        class_map=cv2.resize(class_map, (width, height), interpolation=cv2.INTER_NEAREST),
        lane_prob=cv2.resize(lane_prob, (width, height), interpolation=cv2.INTER_LINEAR))
