"""Speed: every rule here answers "what acceleration would you allow?".

Working in accelerations makes rules easy to combine: the smallest answer
wins. Only the last step turns the winner into pedals.
"""

from __future__ import annotations

import math

from control.config import ControlConfig


def curve_speed(curvature: float, lat_accel_mps2: float) -> float:
    """Fastest speed that keeps v^2 * |curvature| below ``lat_accel_mps2``."""
    return math.sqrt(lat_accel_mps2 / max(abs(curvature), 1e-6))


def required_decel(speed_mps: float, distance_m: float) -> float:
    """Constant deceleration that stops within ``distance_m``: v^2 / (2 d)."""
    if speed_mps <= 0.0:
        return 0.0
    return speed_mps ** 2 / (2.0 * max(distance_m, 0.1))


def stop_accel(speed_mps: float, distance_m: float, decel_mps2: float) -> float:
    """Acceleration allowed when we must stand still ``distance_m`` from here.

    We track the speed profile of a constant-deceleration stop, v = sqrt(2 a d).
    Its slope is infinite at d = 0, which would make the last metre jerky, so
    for d < a (tau = 1 s) it becomes v = d / tau, an exponential glide to the
    line. Shifting the square root by a/2 makes speed and deceleration match at
    the seam. Far away v is large and the result does not restrict anything.
    """
    d = max(distance_m, 0.0)
    if d > decel_mps2:
        reference = math.sqrt(2.0 * decel_mps2 * (d - decel_mps2 / 2.0))
        along_profile = -decel_mps2
    else:
        reference, along_profile = d, -d
    return along_profile + 1.5 * (reference - speed_mps)


def idm_accel(speed: float, desired: float, gap: float, lead_speed: float,
              cfg: ControlConfig) -> float:
    """Intelligent Driver Model (Treiber et al., 2000).

        a = a_max * (1 - (v/v0)^4 - (s*/s)^2)
        s* = s0 + v*T + v*(v - v_lead) / (2*sqrt(a_max*b))

    s* is the gap we would like: a standstill gap, a time headway, and extra
    room when closing in. It never needs an explicit "am I following?" switch.
    """
    a_max, b = cfg.idm_accel_mps2, cfg.idm_decel_mps2
    dynamic = speed * cfg.idm_time_headway_s
    dynamic += speed * (speed - lead_speed) / (2.0 * math.sqrt(a_max * b))
    wanted_gap = cfg.idm_min_gap_m + max(0.0, dynamic)
    free = (speed / max(desired, 0.1)) ** 4
    return a_max * (1.0 - free - (wanted_gap / max(gap, 0.1)) ** 2)


class SpeedController:
    """PI controller on speed. Output is an acceleration.

    P reacts to the error, I learns the steady push needed against drag and
    slopes. There is no D term: differentiating a speed signal mostly amplifies
    noise, and the plant is already well damped by P.
    """

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self._integral = 0.0

    def reset(self) -> None:
        self._integral = 0.0

    def step(self, target_mps: float, speed_mps: float) -> float:
        cfg = self._cfg
        raw = cfg.speed_kp * (target_mps - speed_mps) + self._integral
        return min(max(raw, -cfg.comfort_decel_mps2 * 1.25), cfg.comfort_accel_mps2)

    def learn(self, target_mps: float, speed_mps: float, dt: float) -> None:
        """Integrate the error. Anti-windup by conditional integration.

        The caller invokes this only when our output was actually applied. While
        a red light holds the car, the error is large but says nothing about
        drag; integrating it would make the car leap when the light turns green.
        """
        cfg = self._cfg
        error = target_mps - speed_mps
        if abs(cfg.speed_kp * error) > cfg.comfort_accel_mps2:
            return                            # saturated
        limit = cfg.speed_integral_limit_mps2
        self._integral = min(max(self._integral + cfg.speed_ki * error * dt, -limit), limit)


class PedalMapper:
    """Acceleration -> (throttle, brake), never both, with limited jerk."""

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self._accel = 0.0

    def step(self, accel: float, dt: float, emergency: bool = False) -> tuple[float, float]:
        cfg = self._cfg
        if emergency:
            self._accel = -cfg.max_brake_mps2  # no jerk limit: comfort is moot
        else:
            urgent = accel < -cfg.urgent_decel_mps2
            jerk_down = cfg.urgent_jerk_mps3 if urgent else cfg.jerk_down_mps3
            low = self._accel - jerk_down * dt
            high = self._accel + cfg.jerk_up_mps3 * dt
            # Easing off a hard brake must be quick, or we stop far too early.
            if self._accel < -cfg.comfort_decel_mps2:
                high = self._accel + cfg.jerk_down_mps3 * dt
            self._accel = min(max(accel, low), high)
        a = self._accel
        if a >= 0.0:
            return min(1.0, a / cfg.max_accel_mps2), 0.0
        if a > -cfg.coast_band_mps2:
            return 0.0, 0.0
        return 0.0, min(1.0, -a / cfg.max_brake_mps2)

    def hold(self) -> tuple[float, float]:
        """Stand still."""
        self._accel = 0.0
        return 0.0, self._cfg.hold_brake
