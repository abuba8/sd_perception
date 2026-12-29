"""What ultralytics does around a YOLO11 network, for use without ultralytics.

``to_network`` and ``from_network`` follow ``YOLO.predict`` step by step, so
that the exported ONNX file answers like the original
(``tests/test_web_pilot.py`` compares the two).
"""

from __future__ import annotations

import cv2
import numpy as np

STRIDE = 32
PAD_COLOUR = (114, 114, 114)


def _fit(height: int, width: int, imgsz: int) -> tuple[float, int, int, float, float]:
    """Scale, resized width and height, and the padding on each side."""
    scale = min(imgsz / height, imgsz / width)
    new_w, new_h = round(width * scale), round(height * scale)
    return scale, new_w, new_h, (-new_w % STRIDE) / 2, (-new_h % STRIDE) / 2


def to_network(image_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    """Letterbox to ``imgsz``: RGB, 0..1, shape (1, 3, H, W)."""
    height, width = image_bgr.shape[:2]
    _, new_w, new_h, pad_x, pad_y = _fit(height, width, imgsz)
    if (new_w, new_h) != (width, height):
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    padded = cv2.copyMakeBorder(image_bgr, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=PAD_COLOUR)
    return np.ascontiguousarray(padded[..., ::-1].transpose(2, 0, 1)[None], np.float32) / 255


def from_network(output: np.ndarray, image_size: tuple[int, int], imgsz: int, conf: float,
                 iou: float, classes: list[int] | None = None,
                 max_det: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw output (1, 4 + classes, N) to boxes, scores and class ids, best first.

    Overlapping boxes are suppressed whatever their classes ("agnostic").
    ``image_size`` is (height, width) of the picture given to ``to_network``.
    """
    rows = output[0].T
    scores, ids = rows[:, 4:].max(axis=1), rows[:, 4:].argmax(axis=1)
    keep = scores > conf
    if classes is not None:
        keep &= np.isin(ids, classes)
    rows, scores, ids = rows[keep], scores[keep], ids[keep]
    order = np.argsort(-scores, kind="stable")
    rows, scores, ids = rows[order], scores[order], ids[order]
    centre, half = rows[:, :2], rows[:, 2:4] / 2
    boxes = np.concatenate([centre - half, centre + half], axis=1)
    kept = _suppress(boxes, iou)[:max_det]

    height, width = image_size
    scale, _, _, pad_x, pad_y = _fit(height, width, imgsz)
    pad = [round(pad_x - 0.1), round(pad_y - 0.1)] * 2
    boxes = (boxes[kept] - pad) / scale
    return (boxes.clip(0, [width, height] * 2).astype(np.float32), scores[kept], ids[kept])


def _suppress(boxes: np.ndarray, iou: float) -> list[int]:
    """Non-maximum suppression over boxes that are sorted best first."""
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    left = np.arange(len(boxes))
    kept = []
    while len(left):
        best, left = left[0], left[1:]
        kept.append(int(best))
        size = np.clip(np.minimum(boxes[left, 2:], boxes[best, 2:])
                       - np.maximum(boxes[left, :2], boxes[best, :2]), 0, None)
        shared = size[:, 0] * size[:, 1]
        left = left[shared / (areas[left] + areas[best] - shared + 1e-9) <= iou]
    return kept
