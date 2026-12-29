"""Dead reckoning: where has the car moved since a given moment?

The only motion sensor is the speedometer, but we also know which wheel angle
we commanded, and the kinematic bicycle model turns those two into motion:

    ds = v * dt            dpsi = ds * curvature,   curvature = tan(delta) / L

It drifts, so it is never used for long. Over a second or two it is accurate
enough for three jobs the camera cannot do: undo the age of an image, keep the
lane alive through a detection dropout, and count down the last metres to a
stop sign that has already left the picture.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class Motion:
    """Displacement of the vehicle frame, expressed in the older frame."""

    dx: float = 0.0
    dy: float = 0.0
    dpsi: float = 0.0


@dataclass(frozen=True)
class _Pose:
    t: float
    x: float        # camera position in the frame where we started
    y: float
    psi: float
    s: float        # distance driven


class Odometry:
    """Integrates speed and commanded curvature, with a short history."""

    HISTORY_S = 3.0

    def __init__(self, camera_to_rear_axle_m: float) -> None:
        self._lever = camera_to_rear_axle_m
        self._poses: list[_Pose] = []

    @property
    def s(self) -> float:
        """Odometer reading (m)."""
        return self._poses[-1].s if self._poses else 0.0

    def update(self, t: float, dt: float, speed_mps: float, curvature: float) -> None:
        """Advance to time ``t``, ``dt`` seconds after the previous update."""
        if not self._poses:
            self._poses.append(_Pose(t, 0.0, 0.0, 0.0, 0.0))
            return
        p = self._poses[-1]
        ds = speed_mps * dt
        dpsi = ds * curvature
        # The rear axle moves along its heading (midpoint rule); the camera is
        # bolted on ahead of it, so it also swings sideways when we turn.
        mid = p.psi + dpsi / 2.0
        psi = p.psi + dpsi
        x = p.x + ds * math.cos(mid) + self._lever * (math.cos(psi) - math.cos(p.psi))
        y = p.y + ds * math.sin(mid) + self._lever * (math.sin(psi) - math.sin(p.psi))
        self._poses.append(_Pose(t, x, y, psi, p.s + ds))
        while self._poses[0].t < t - self.HISTORY_S:
            self._poses.pop(0)

    def s_at(self, t: float) -> float:
        """Odometer reading at an earlier time."""
        return self._at(t).s

    def since(self, t: float) -> Motion:
        """Motion of the vehicle frame from time ``t`` until now."""
        if not self._poses:
            return Motion()
        a, b = self._at(t), self._poses[-1]
        wx, wy = b.x - a.x, b.y - a.y
        c, s = math.cos(a.psi), math.sin(a.psi)
        return Motion(dx=c * wx + s * wy, dy=-s * wx + c * wy, dpsi=b.psi - a.psi)

    def _at(self, t: float) -> _Pose:
        """Pose at ``t``, linearly interpolated and clamped to the history."""
        if not self._poses:
            return _Pose(t, 0.0, 0.0, 0.0, 0.0)
        i = bisect_right([p.t for p in self._poses], t)
        if i == 0:
            return self._poses[0]
        if i == len(self._poses):
            return self._poses[-1]
        a, b = self._poses[i - 1], self._poses[i]
        w = (t - a.t) / (b.t - a.t)
        return _Pose(t, *(getattr(a, k) + w * (getattr(b, k) - getattr(a, k))
                          for k in ("x", "y", "psi", "s")))
