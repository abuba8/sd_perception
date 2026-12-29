"""A lane estimate that survives noise, dropouts and wrong detections.

This is a predict/correct filter. *Predict*: the lane is painted on the road,
so between two frames it moves in the vehicle frame exactly opposite to the
car. *Correct*: blend in the new measurement. Because the prediction already
accounts for our own motion, heavy smoothing does not add the lag that plain
averaging would.
"""

from __future__ import annotations

import math
from dataclasses import replace

from control.config import ControlConfig
from control.odometry import Motion
from perception.types import EgoLane

_CHECK_AT_M = 8.0   # where two lane estimates are compared: near, but in view


def shift_lane(lane: EgoLane, motion: Motion) -> EgoLane:
    """Express ``lane`` in the vehicle frame after the car moved by ``motion``.

    Substituting x -> x + dx in the parabola and removing the car's sideways
    move and rotation (small angles) gives the new coefficients directly.
    """
    c0, c1, c2 = lane.coeffs
    dx = motion.dx
    coeffs = (c0 + c1 * dx + c2 * dx * dx - motion.dy,
              c1 + 2.0 * c2 * dx - motion.dpsi,
              c2)
    return replace(lane, coeffs=coeffs, x_max_m=lane.x_max_m - dx)


class LaneMemory:
    """Keeps the best current ``lane`` and how long we have been blind."""

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self.lane: EgoLane | None = None
        self.blind_s = 0.0            # time since the last accepted measurement
        self.blind_m = 0.0            # distance driven since then
        self._disagree_s = 0.0

    def predict(self, motion: Motion, dt: float) -> None:
        """Move the remembered lane by our own motion."""
        self.blind_s += dt
        self.blind_m += max(0.0, motion.dx)
        if self.lane is not None:
            self.lane = shift_lane(self.lane, motion)

    def correct(self, measured: EgoLane | None, motion_since_image: Motion, dt: float) -> None:
        """Blend in a lane measured in an image taken ``motion_since_image`` ago."""
        cfg = self._cfg
        if not self._usable(measured):
            return
        assert measured is not None
        now = shift_lane(measured, motion_since_image)
        if self.lane is None or self.blind_s > cfg.lane_blind_ok_s:
            self._accept(now)
            return

        # A lane cannot jump sideways. If it seems to, the detector has probably
        # locked on to a neighbouring line; only believe it if it insists.
        if abs(now.y_at(_CHECK_AT_M) - self.lane.y_at(_CHECK_AT_M)) > cfg.lane_jump_m:
            self._disagree_s += dt
            if self._disagree_s >= cfg.lane_jump_accept_s:
                self._accept(now)
            return

        gain = (1.0 - math.exp(-dt / cfg.lane_filter_tau_s)) * min(1.0, 0.3 + now.confidence)
        blended = tuple(old + gain * (new - old)
                        for old, new in zip(self.lane.coeffs, now.coeffs))
        width = self.lane.width_m + gain * (now.width_m - self.lane.width_m)
        self._accept(replace(now, coeffs=blended, width_m=width))

    def _accept(self, lane: EgoLane) -> None:
        self.lane = lane
        self.blind_s = self.blind_m = self._disagree_s = 0.0

    def _usable(self, lane: EgoLane | None) -> bool:
        cfg = self._cfg
        return (lane is not None
                and lane.source != "memory"      # perception's guess; ours uses odometry
                and lane.confidence >= cfg.lane_min_confidence
                and cfg.lane_min_width_m <= lane.width_m <= cfg.lane_max_width_m
                and all(math.isfinite(c) for c in lane.coeffs))
