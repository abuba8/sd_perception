"""Pinhole camera on a car: pixels <-> metres on the road.

Why this exists: networks answer in pixels, a controller needs metres. One
camera cannot measure depth in general, but almost everything we care about
(lane paint, tyres, feet) touches a surface we know: the road. If the road is a
flat plane a known height below a camera with a known tilt, then every pixel
below the horizon corresponds to exactly one point on that plane.

Derivation (vehicle frame: x forward, y left, z up; camera at (0, 0, h))
------------------------------------------------------------------------
For pixel (u, v) define the normalised image coordinates

    a = (u - cx) / fx      (how far right)
    b = (v - cy) / fy      (how far down)

With the camera pitched down by p, its axes in the vehicle frame are

    forward = ( cos p,  0, -sin p)
    right   = ( 0,     -1,  0    )
    down    = (-sin p,  0, -cos p)

so the viewing ray is ``forward + a*right + b*down``. Walking along it until
the height has dropped by h gives the scale t and the ground point:

    t = h / (sin p + b cos p)
    x = t (cos p - b sin p)
    y = -a t

The denominator is zero at b = -tan p. That row is the horizon: rays at or
above it never meet the road.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from perception.types import BBox

# A box whose bottom is this close to the image's lower edge is taken as cut off.
_CUT_OFF_MARGIN_PX = 2
# Beyond this, one pixel of error in the bottom edge moves the ground-plane
# answer by more than ~10 m, so apparent size is used instead.
_MAX_GROUND_DISTANCE_M = 80.0


@dataclass(frozen=True)
class CameraModel:
    """Intrinsics plus mounting of one forward-facing camera."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    pitch_rad: float = 0.0  # + = camera looks down
    # Is our own bonnet in the picture? If not, "ego car" pixels are a mistake.
    bonnet_visible: bool = True
    # Calibration of known object sizes: real heights (m) in the scenes this
    # camera sees, where they differ from pipeline.DEFAULT_HEIGHTS_M.
    object_heights: Mapping[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraModel":
        """Load a camera file; pitch may be given as pitch_rad or pitch_deg."""
        data = yaml.safe_load(Path(path).read_text())
        if "pitch_rad" in data:
            pitch = float(data["pitch_rad"])
        else:
            pitch = float(np.deg2rad(data.get("pitch_deg", 0.0)))
        width, height = int(data["width"]), int(data["height"])
        return cls(
            width=width,
            height=height,
            fx=float(data["fx"]),
            fy=float(data.get("fy", data["fx"])),
            cx=float(data.get("cx", width / 2.0)),
            cy=float(data.get("cy", height / 2.0)),
            height_m=float(data["height_m"]),
            pitch_rad=pitch,
            bonnet_visible=bool(data.get("bonnet_visible", True)),
            object_heights={str(k): float(v)
                            for k, v in (data.get("object_heights") or {}).items()},
        )

    def scaled(self, width: int, height: int) -> "CameraModel":
        """The same camera after its image was resized to width x height."""
        sx, sy = width / self.width, height / self.height
        return replace(self, width=width, height=height, fx=self.fx * sx,
                       cx=self.cx * sx, fy=self.fy * sy, cy=self.cy * sy)

    def with_pitch(self, pitch_rad: float) -> "CameraModel":
        return replace(self, pitch_rad=pitch_rad)

    # ------------------------------------------------------------------ #
    # Ground plane <-> image
    # ------------------------------------------------------------------ #
    @property
    def horizon_row(self) -> float:
        """Image row where a flat road vanishes."""
        return self.cy - self.fy * float(np.tan(self.pitch_rad))

    def pixel_to_ground(self, uv: np.ndarray) -> np.ndarray:
        """(N, 2) pixels -> (N, 2) metres (x, y); nan at or above the horizon."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        a = (uv[:, 0] - self.cx) / self.fx
        b = (uv[:, 1] - self.cy) / self.fy
        sin_p, cos_p = np.sin(self.pitch_rad), np.cos(self.pitch_rad)
        drop = sin_p + b * cos_p
        drop = np.where(drop > 1e-6, drop, np.nan)
        t = self.height_m / drop
        return np.stack([t * (cos_p - b * sin_p), -a * t], axis=1)

    def ground_to_pixel(self, xy: np.ndarray, z: float = 0.0) -> np.ndarray:
        """(N, 2) metres -> (N, 2) pixels; nan behind the camera.

        ``z`` is the height of the points above the road (0 = on it).
        """
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        sin_p, cos_p = np.sin(self.pitch_rad), np.cos(self.pitch_rad)
        below = self.height_m - z
        depth = xy[:, 0] * cos_p + below * sin_p
        depth = np.where(depth > 1e-3, depth, np.nan)
        down = below * cos_p - xy[:, 0] * sin_p
        u = self.cx - self.fx * xy[:, 1] / depth
        v = self.cy + self.fy * down / depth
        return np.stack([u, v], axis=1)

    # ------------------------------------------------------------------ #
    # Objects
    # ------------------------------------------------------------------ #
    def distance_from_height(self, bbox: BBox, real_height_m: float) -> tuple[float, float]:
        """(x, y) from similar triangles: depth = fy * real height / box height."""
        x1, y1, x2, y2 = bbox
        depth = self.fy * real_height_m / max(1.0, float(y2 - y1))
        a = ((x1 + x2) / 2.0 - self.cx) / self.fx
        b = ((y1 + y2) / 2.0 - self.cy) / self.fy
        forward = np.cos(self.pitch_rad) - b * np.sin(self.pitch_rad)
        return float(depth * forward), float(-a * depth)

    def object_distance(self, bbox: BBox, real_height_m: float | None = None,
                        on_ground: bool = True) -> tuple[float, float]:
        """(x forward, y left) in metres of the object in ``bbox``.

        Road users stand on the road, so the middle of the box's bottom edge is
        a ground point: exact geometry, no assumption about their size. The
        known real height takes over when that fails:

        * bottom edge at or near the horizon: one pixel is worth many metres;
        * bottom edge cut off by the image border: the true contact point is
          lower, hence closer, than the edge we see. Both estimates are then
          upper bounds, so the smaller one is returned (the safe side).

        ``on_ground=False`` is for signs and lights on poles, whose bottom edge
        says nothing about the road. Returns nan if nothing can be computed.
        """
        x1, _, x2, y2 = bbox
        if not on_ground:
            if real_height_m is None:
                raise ValueError("objects off the ground need real_height_m")
            return self.distance_from_height(bbox, real_height_m)

        ground_x, ground_y = self.pixel_to_ground(
            np.array([[(x1 + x2) / 2.0, y2]]))[0]
        usable = np.isfinite(ground_x) and ground_x <= _MAX_GROUND_DISTANCE_M
        if real_height_m is None:
            return float(ground_x), float(ground_y)
        if not usable:
            return self.distance_from_height(bbox, real_height_m)
        if y2 >= self.height - _CUT_OFF_MARGIN_PX:
            by_height = self.distance_from_height(bbox, real_height_m)
            if by_height[0] < ground_x:
                return by_height
        return float(ground_x), float(ground_y)


    def distance_sigma(self, distance_m: float, pixel_error: float = 1.5) -> float:
        """Uncertainty of a ground-plane distance.

        x = fy h / (rows below the horizon), so dx = x^2 / (fy h) per row: the
        error grows with the square of the distance.
        """
        return 0.1 + pixel_error * distance_m ** 2 / (self.fy * self.height_m)


# ---------------------------------------------------------------------- #
# Inverse perspective mapping (bird's-eye view)
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class BirdsEyeView:
    """A top-down raster of the road: row 0 = farthest, column 0 = far left."""

    x_max_m: float = 40.0
    y_max_m: float = 8.0
    pixels_per_metre: float = 10.0

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        return (int(round(2 * self.y_max_m * self.pixels_per_metre)),
                int(round(self.x_max_m * self.pixels_per_metre)))

    def to_pixel(self, xy: np.ndarray) -> np.ndarray:
        """(N, 2) metres -> (N, 2) raster pixels."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return np.stack([(self.y_max_m - xy[:, 1]) * self.pixels_per_metre,
                         (self.x_max_m - xy[:, 0]) * self.pixels_per_metre], axis=1)

    def warp(self, image: np.ndarray, camera: CameraModel) -> np.ndarray:
        """Inverse perspective mapping.

        Plane-to-plane projection is a homography, so four ground points and
        their pixels determine the whole warp. Anything not on the road (cars,
        poles) comes out smeared away from the camera: that is expected.
        """
        near, far, side = 4.0, self.x_max_m, self.y_max_m
        ground = np.array([[near, side], [near, -side], [far, side], [far, -side]])
        homography = cv2.getPerspectiveTransform(
            camera.ground_to_pixel(ground).astype(np.float32),
            self.to_pixel(ground).astype(np.float32))
        return cv2.warpPerspective(image, homography, self.size)


# ---------------------------------------------------------------------- #
# Calibration from footage
# ---------------------------------------------------------------------- #
def vanishing_point(lines: np.ndarray) -> tuple[float, float]:
    """Least-squares meeting point of image lines given as (N, 4) x1 y1 x2 y2.

    Lines parallel on the road meet at one image point. With unit normal n and
    a point q on each line, the best p minimises sum (n . (p - q))^2, which is
    a 2x2 linear system.
    """
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    direction = lines[:, 2:] - lines[:, :2]
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    offsets = np.sum(normal * lines[:, :2], axis=1)
    point, *_ = np.linalg.lstsq(normal, offsets, rcond=None)
    return float(point[0]), float(point[1])


def pitch_from_vanishing_row(row: float, fy: float, cy: float) -> float:
    """Pitch (+ = down) that puts the horizon on ``row``."""
    return float(np.arctan2(cy - row, fy))
