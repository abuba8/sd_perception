"""Synthetic road scenes with exactly known lanes, rendered through CameraModel.

Lanes are true circular arcs, not the quadratics the estimator fits, so the
model error of the quadratic is part of every measured error.
"""

from __future__ import annotations

import cv2
import numpy as np

from perception.geometry import CameraModel
from perception.types import SEG_LANE, SEG_ROAD, SEG_UNDRIVABLE, SegmentationResult


def arc(offset: float, heading: float, curvature: float, x: np.ndarray) -> np.ndarray:
    """y(x) of the curve ``offset`` left of a path through the car.

    The path starts at the origin with ``heading`` and constant ``curvature``;
    a parallel curve of a circle is a circle with the same centre.
    """
    if abs(curvature) < 1e-6:
        return np.tan(heading) * x + offset / np.cos(heading)
    radius = 1.0 / curvature
    centre_x, centre_y = -radius * np.sin(heading), radius * np.cos(heading)
    inside = (radius - offset) ** 2 - (x - centre_x) ** 2
    return centre_y - np.sign(radius) * np.sqrt(np.where(inside > 0, inside, np.nan))


def paint_strip(image: np.ndarray, camera: CameraModel, x: np.ndarray,
                y_left: np.ndarray, y_right: np.ndarray, value: float) -> None:
    """Fill the ground area between two curves."""
    ok = np.isfinite(y_left) & np.isfinite(y_right)
    if ok.sum() < 2:
        return
    left = camera.ground_to_pixel(np.stack([x[ok], y_left[ok]], axis=1))
    right = camera.ground_to_pixel(np.stack([x[ok], y_right[ok]], axis=1))
    polygon = np.vstack([left, right[::-1]])
    shift = 4  # sub-pixel accuracy
    cv2.fillPoly(image, [np.round(polygon * 2 ** shift).astype(np.int32)], value,
                 lineType=cv2.LINE_AA if image.dtype == np.uint8 else cv2.LINE_8,
                 shift=shift)


def render(camera: CameraModel, offset: float = 0.0, heading: float = 0.0,
           curvature: float = 0.0, width: float = 3.6, left: str = "solid",
           right: str = "dashed", extra_offsets: tuple[float, ...] = (),
           dash_phase: float = 0.0, noise: float = 0.0, stop_line_at: float | None = None,
           zebra_at: float | None = None, x_far: float = 60.0,
           seed: int = 0) -> SegmentationResult:
    """One frame. ``offset`` = lane centre relative to the car, + = left.

    ``left`` / ``right``: "solid", "dashed" (3 m paint, 9 m gap) or "none".
    ``noise``: share of random false-paint blobs and of missing paint.
    """
    rng = np.random.default_rng(seed)
    paint = np.zeros((camera.height, camera.width), np.uint8)
    road = np.zeros_like(paint)
    x = np.arange(1.5, x_far, 0.1)
    paint_strip(road, camera, x, arc(offset + 1.5 * width + 0.4, heading, curvature, x),
                arc(offset - width / 2 - 0.4, heading, curvature, x), 255)

    lines = [(offset + width / 2, left), (offset - width / 2, right)]
    lines += [(offset + extra, "dashed") for extra in extra_offsets]
    for line_offset, style in lines:
        if style == "none":
            continue
        pieces = [x]
        if style == "dashed":
            starts = np.arange(dash_phase - 12.0, x_far, 12.0)
            pieces = [x[(x >= s) & (x <= s + 3.0)] for s in starts]
        for piece in pieces:
            if len(piece) > 1:
                paint_strip(paint, camera, piece,
                            arc(line_offset + 0.07, heading, curvature, piece),
                            arc(line_offset - 0.07, heading, curvature, piece), 255)
    if stop_line_at is not None:
        s = np.array([stop_line_at, stop_line_at + 0.5])
        paint_strip(paint, camera, s, np.full(2, offset + width / 2),
                    np.full(2, offset - width / 2), 255)
    if zebra_at is not None:
        s = np.array([zebra_at, zebra_at + 3.0])
        for bar in np.arange(offset - width, offset + width, 1.0):
            paint_strip(paint, camera, s, np.full(2, bar + 0.25), np.full(2, bar - 0.25), 255)

    if noise > 0:
        horizon = int(max(0, camera.horizon_row)) + 5
        for _ in range(int(60 * noise)):
            u, v = rng.integers(0, camera.width), rng.integers(horizon, camera.height)
            size = max(2, int((v - horizon) * 0.08))
            erase = rng.random() < 0.5
            cv2.ellipse(paint, (int(u), int(v)), (size, max(1, size // 2)),
                        float(rng.uniform(0, 180)), 0, 360, 0 if erase else 255, -1)
    prob = cv2.GaussianBlur(paint, (3, 3), 0).astype(np.float32) / 255.0
    if noise > 0:
        prob = np.clip(prob + rng.normal(0, 0.1, prob.shape).astype(np.float32), 0, 1)
    class_map = np.full(paint.shape, SEG_UNDRIVABLE, np.uint8)
    class_map[road > 0] = SEG_ROAD
    class_map[(paint > 127) & (road > 0)] = SEG_LANE
    return SegmentationResult(class_map=class_map, lane_prob=prob)


def centre_error(ego, offset: float, heading: float, curvature: float,
                 x: np.ndarray = np.arange(5.0, 25.1, 1.0)) -> np.ndarray:
    """|estimated - true| centreline position in metres at each x."""
    truth = arc(offset, heading, curvature, x)
    ok = np.isfinite(truth)
    return np.abs(ego.y_at(x[ok]) - truth[ok])
