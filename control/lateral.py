"""Steering: follow the lane centreline.

Both laws return a road-wheel angle ``delta`` for a kinematic bicycle, whose
path curvature is ``kappa = tan(delta) / wheelbase``. Left is positive.
"""

from __future__ import annotations

import math

from control.config import ControlConfig
from perception.types import EgoLane


def lane_curvature(lane: EgoLane, x: float = 0.0) -> float:
    """Signed curvature (1/m) of the centreline: y'' / (1 + y'^2)^1.5."""
    _, c1, c2 = lane.coeffs
    slope = c1 + 2.0 * c2 * x
    return 2.0 * c2 / (1.0 + slope * slope) ** 1.5


def lookahead_distance(speed_mps: float, cfg: ControlConfig) -> float:
    """Farther at speed (stable), nearer when slow (precise)."""
    distance = cfg.lookahead_base_m + cfg.lookahead_time_s * speed_mps
    return min(max(distance, cfg.lookahead_min_m), cfg.lookahead_max_m)


def pure_pursuit_curvature(lane: EgoLane, lookahead_m: float, rear_axle_x: float) -> float:
    """Curvature of the arc from the rear axle through a point on the centreline.

    An arc that leaves the axle along the car's heading and passes through a
    point ``lookahead`` away and ``y`` to the side has curvature 2*y/lookahead^2.
    The lane is given from the camera, so the axle sits at x = ``rear_axle_x``
    (negative) and the goal point solves (x - rear_axle_x)^2 + y(x)^2 = L^2.
    """
    x = lookahead_m + rear_axle_x
    for _ in range(4):                       # fixed point; converges fast
        y = lane.y_at(x)
        x = math.sqrt(max(1.0, lookahead_m ** 2 - y * y)) + rear_axle_x
    y = lane.y_at(x)
    return 2.0 * y / ((x - rear_axle_x) ** 2 + y * y)


def stanley_angle(lane: EgoLane, speed_mps: float, cfg: ControlConfig) -> float:
    """Stanley: cancel heading error, plus an angle proportional to the offset.

    Errors are taken at the front axle. Simpler to reason about than pure
    pursuit, but it reads the lane right at the bumper, where the camera sees
    nothing and the estimate is an extrapolation.
    """
    front_x = cfg.wheelbase_m - cfg.camera_to_rear_axle_m
    _, c1, c2 = lane.coeffs
    heading = math.atan(c1 + 2.0 * c2 * front_x)
    offset = lane.y_at(front_x)
    return heading + math.atan2(cfg.stanley_gain * offset,
                                cfg.stanley_softening_mps + speed_mps)


class LateralController:
    """Turns the lane estimate into a smooth, limited steering command."""

    def __init__(self, config: ControlConfig) -> None:
        if config.lateral_method not in ("pure_pursuit", "stanley"):
            raise ValueError(f"unknown lateral_method {config.lateral_method!r}")
        self._cfg = config
        self.wheel_angle = 0.0           # rad, last commanded
        self._curvature_ff = 0.0         # smoothed lane curvature

    @property
    def path_curvature(self) -> float:
        """Curvature the car is currently driving (1/m)."""
        return math.tan(self.wheel_angle) / self._cfg.wheelbase_m

    @property
    def steer(self) -> float:
        """Last command, normalised to -1..1."""
        return self.wheel_angle / self._cfg.max_wheel_angle_rad

    def step(self, lane: EgoLane | None, speed_mps: float, dt: float) -> float:
        """New normalised steer. With no lane at all, keep the wheel still."""
        if lane is not None:
            self._move_towards(self._desired_angle(lane, speed_mps, dt), speed_mps, dt)
        return self.steer

    def _desired_angle(self, lane: EgoLane, speed: float, dt: float) -> float:
        cfg = self._cfg
        if cfg.lateral_method == "stanley":
            return stanley_angle(lane, speed, cfg)

        blend = 1.0 - math.exp(-dt / cfg.curvature_tau_s)
        self._curvature_ff += blend * (lane_curvature(lane) - self._curvature_ff)
        pursuit = pure_pursuit_curvature(
            lane, lookahead_distance(speed, cfg), -cfg.camera_to_rear_axle_m)
        # Feed-forward + feedback. On a perfect arc pursuit already returns the
        # lane's curvature, so the bracket is the pure *error* response. Scaling
        # only that calms the steering without cutting corners, which lowering
        # the gain of the whole expression would do.
        curvature = self._curvature_ff + cfg.feedback_gain * (pursuit - self._curvature_ff)
        return math.atan(curvature * cfg.wheelbase_m)

    def _move_towards(self, target: float, speed: float, dt: float) -> None:
        cfg = self._cfg
        # Physical sanity: lateral acceleration v^2 * kappa stays bounded, so a
        # bad lane at speed can never turn into a violent swerve.
        grip = math.atan(cfg.wheelbase_m * cfg.max_steer_lat_accel_mps2 / max(speed, 1.0) ** 2)
        limit = min(cfg.max_wheel_angle_rad, grip)
        target = min(max(target, -limit), limit)
        change = (1.0 - math.exp(-dt / cfg.steer_tau_s)) * (target - self.wheel_angle)
        max_change = cfg.steer_rate_rad_s * dt
        self.wheel_angle += min(max(change, -max_change), max_change)
