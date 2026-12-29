"""The driver: camera scene + speedometer in, steering and pedals out.

One step:
    odometry -> undo image age -> lane memory -> obstacles, signs, lights
             -> behaviour (acceleration, mode) -> pedals
             -> steering
"""

from __future__ import annotations

from control.behavior import BehaviorPlanner, Mode
from control.clearance import ClearanceGuard
from control.config import ControlConfig
from control.lane_memory import LaneMemory, shift_lane
from control.lateral import LateralController
from control.longitudinal import PedalMapper
from control.obstacles import ObstacleTracker
from control.odometry import Motion, Odometry
from control.road_rules import (NewSightings, SpeedLimitRule, StopSignRule, StopSignState,
                                TrafficLightRule)
from control.takeover import TakeoverRule
from perception.types import ControlCommand, EgoLane, EgoState, ScenePerception

_STRAIGHT_AHEAD = EgoLane(coeffs=(0.0, 0.0, 0.0), width_m=3.5, confidence=0.0)


class DrivingController:
    """Call ``step`` for every new speed reading.

    ``scene`` may be older than ``ego`` (networks take time): the difference of
    their timestamps is compensated. The same scene may also be passed again,
    which lets control run faster than perception.
    """

    def __init__(self, config: ControlConfig | None = None) -> None:
        self.config = config or ControlConfig()
        self.reset()

    def reset(self) -> None:
        """Forget everything. Call when the car is moved to a new place."""
        cfg = self.config
        self._odometry = Odometry(cfg.camera_to_rear_axle_m)
        self._stop_sign = StopSignRule(cfg)
        self._light = TrafficLightRule(cfg)
        self._limits = SpeedLimitRule(cfg)
        self._new_signs, self._new_lights = NewSightings(), NewSightings()
        self._takeover = TakeoverRule(cfg)
        self._wait = ""
        self._last_t: float | None = None
        self._last_image_t: float | None = None
        self.take_over()

    def take_over(self) -> None:
        """Call when a human hands over the wheel.

        While they drove, ``step`` was called all the same, so signs, limits and
        lights along the road are known and stay. What was placed relative to
        our own steering is wrong if somebody else steered: look at it afresh.
        """
        cfg = self.config
        self._lane = LaneMemory(cfg)
        self._obstacles = ObstacleTracker(cfg)
        self._clearance = ClearanceGuard(cfg)
        self._behavior = BehaviorPlanner(cfg)
        self._lateral = LateralController(cfg)
        self._pedals = PedalMapper(cfg)

    @property
    def lane(self) -> EgoLane | None:
        """The filtered lane the car is steering by, for display and debugging."""
        return self._lane.lane

    @property
    def speed_limit_kmh(self) -> float:
        """The limit currently obeyed."""
        return self._limits.limit_kmh

    @property
    def stop_sign_distance_m(self) -> float | None:
        """Camera to the stop sign being approached, if any."""
        if self._stop_sign.state is not StopSignState.APPROACHING:
            return None
        return self._stop_sign.position_s - self._odometry.s

    def step(self, scene: ScenePerception, ego: EgoState) -> ControlCommand:
        cfg = self.config
        dt = cfg.nominal_dt_s if self._last_t is None else ego.timestamp_s - self._last_t
        dt = min(max(dt, 1e-3), cfg.max_dt_s)
        previous_t, self._last_t = self._last_t, ego.timestamp_s

        speed = max(0.0, ego.speed_mps)
        self._odometry.update(ego.timestamp_s, dt, speed, self._lateral.path_curvature)
        moved = Motion() if previous_t is None else self._odometry.since(previous_t)
        self._lane.predict(moved, dt)
        self._obstacles.predict(dt)

        new_image = self._last_image_t is None or scene.timestamp_s > self._last_image_t
        age = ego.timestamp_s - scene.timestamp_s
        if new_image and age <= cfg.max_latency_s:
            image_dt = dt if self._last_image_t is None else scene.timestamp_s - self._last_image_t
            self._observe(scene, speed, min(image_dt, cfg.max_dt_s))
            self._wait = self._takeover.step(scene, min(image_dt, cfg.max_dt_s))
            self._last_image_t = scene.timestamp_s

        s_now = self._odometry.s
        self._stop_sign.advance(s_now, speed, dt)
        self._light.advance(s_now, speed, dt)
        self._limits.advance(s_now, dt)
        self._obstacles.refresh_corridor(s_now, dt)
        ahead = self._obstacles.confirmed(s_now)
        self._clearance.advance(ahead, self._obstacles.obstacles, s_now, speed, dt)
        plan = self._behavior.plan(self._lane, ahead, self._clearance, self._stop_sign,
                                   self._light, self._limits, s_now, speed, dt)

        steer = self._lateral.step(self._lane.lane, speed, dt)
        throttle, brake = (self._pedals.hold() if plan.mode is Mode.STOPPED
                           else self._pedals.step(plan.accel_mps2, dt, plan.emergency))
        return ControlCommand(steer=steer, throttle=throttle, brake=brake, mode=plan.mode.value,
                              target_speed_mps=plan.target_speed_mps, reason=plan.reason,
                              wait=self._wait)

    def _observe(self, scene: ScenePerception, speed: float, image_dt: float) -> None:
        """Feed one image to the memories, placed where it was taken."""
        t = scene.timestamp_s
        s_image = self._odometry.s_at(t)
        self._lane.correct(scene.ego_lane, self._odometry.since(t), image_dt)

        # Objects are judged against the lane, in the frame of their own image.
        # Shifting the filtered lane *back* undoes the motion since then.
        lane = self._lane.lane
        if lane is not None:
            m = self._odometry.since(t)
            lane = shift_lane(lane, Motion(-m.dx, -m.dy, -m.dpsi))
        width = scene.image_width
        self._obstacles.update(scene.tracks, lane or _STRAIGHT_AHEAD, s_image, speed, width)
        self._clearance.observe(scene.free_space, s_image)
        # Signs and lights may stem from an earlier image: use the odometer of then.
        for seen_at, signs in self._new_signs.take(scene.signs, t):
            s_seen = self._odometry.s_at(seen_at)
            self._stop_sign.observe(signs, s_seen, width, lane)
            self._limits.observe(signs, s_seen, width, lane)
        for seen_at, lights in self._new_lights.take(scene.traffic_lights, t):
            self._light.observe(lights, self._odometry.s_at(seen_at), width, lane)
