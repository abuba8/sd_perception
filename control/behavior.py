"""Behaviour: which rule is in charge right now?

Every rule proposes the largest acceleration it can accept. The smallest
proposal wins and names the driving mode. That keeps the rules independent (a
red light does not need to know about the car in front) and errs on the safe
side by construction: adding a rule can only make the car more careful.

    mode        meaning
    cruise      nothing in the way: keep the target speed
    follow      a slower vehicle ahead sets the pace (IDM)
    stopping    braking for a stop sign, a light or a pedestrian
    stopped     standing for one of those, or behind a standing vehicle
    lost        the lane has not been seen for too long: slow down and stop
    emergency   a collision is close: full brake
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from control.clearance import ClearanceGuard
from control.config import ControlConfig
from control.lane_memory import LaneMemory
from control.lateral import lane_curvature
from control.longitudinal import SpeedController, curve_speed, idm_accel, required_decel, stop_accel
from control.obstacles import Obstacle
from control.road_rules import (LightDecision, SpeedLimitRule, StopSignRule, StopSignState,
                                TrafficLightRule)
from perception.types import CLASS_PEDESTRIAN


class Mode(str, Enum):
    CRUISE = "cruise"
    FOLLOW = "follow"
    STOPPING = "stopping"
    STOPPED = "stopped"
    LOST = "lost"
    EMERGENCY = "emergency"


@dataclass(frozen=True)
class Proposal:
    """One rule's opinion."""

    accel_mps2: float
    mode: Mode
    reason: str


@dataclass(frozen=True)
class Plan:
    """What the longitudinal layer should do now."""

    accel_mps2: float
    mode: Mode
    reason: str
    target_speed_mps: float

    @property
    def emergency(self) -> bool:
        return self.mode is Mode.EMERGENCY

    @property
    def hold(self) -> bool:
        return self.mode is Mode.STOPPED


class BehaviorPlanner:
    """Combines all rules into a ``Plan``."""

    MODE_DEBOUNCE_S = 0.3      # cruise <-> follow must persist this long

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self._speed = SpeedController(config)
        self._emergency = False
        self._mode = Mode.LOST
        self._pending_s = 0.0

    def plan(self, lane: LaneMemory, ahead: list[Obstacle], clearance: ClearanceGuard,
             stop_sign: StopSignRule, light: TrafficLightRule, limits: SpeedLimitRule,
             s_now: float, speed: float, dt: float) -> Plan:
        """Ask every rule, take the most careful answer. ``ahead``: confirmed obstacles."""
        target, target_reason = min(self._road_caps(lane, light, limits, s_now)
                                    + self._pedestrian_caps(ahead, s_now), key=lambda c: c[0])
        cruise = Proposal(self._speed.step(target, speed), Mode.CRUISE, target_reason)
        proposals = [cruise]
        proposals += self._lane_rule(lane, speed)
        proposals += self._sign_rules(stop_sign, light, s_now, speed)
        proposals += self._obstacle_rules(ahead, s_now, speed)
        proposals += self._clearance_rules(clearance, ahead, s_now, speed)
        # An emergency overrides rather than competes: another rule may ask for
        # the same full brake, but only this mode skips the comfort jerk limit.
        emergency = self._emergency_rule(ahead, s_now, speed)

        winner = emergency or min(proposals, key=lambda p: p.accel_mps2)
        if winner is cruise:
            self._speed.learn(target, speed, dt)
        winner = self._stand_still(winner, speed)
        if winner.mode is Mode.STOPPED:
            self._speed.reset()
        mode = self._debounce(winner.mode, dt)
        shown = target if winner.mode in (Mode.CRUISE, Mode.FOLLOW) else 0.0
        return Plan(winner.accel_mps2, mode, winner.reason, shown)

    # --- target speed ------------------------------------------------------- #

    def _road_caps(self, lane: LaneMemory, light: TrafficLightRule,
                   limits: SpeedLimitRule, s_now: float) -> list[tuple[float, str]]:
        """Speed caps (m/s, reason) from limits, lane and lights."""
        cfg = self._cfg
        limit = min(limits.allowed_speed(s_now) * cfg.speed_limit_margin, cfg.max_speed_mps)
        caps = [(limit, f"limit {limits.limit_kmh:.0f} km/h")]
        if lane.lane is not None:
            curvature = lane_curvature(lane.lane)
            caps.append((curve_speed(curvature, cfg.curve_lat_accel_mps2), "curve"))
        if lane.lane is not None and lane.blind_s <= cfg.lane_blind_ok_s:   # else: _lane_rule
            # Never drive faster than we can stop within the lane we see.
            seen = max(lane.lane.x_max_m - cfg.camera_to_bumper_m, 1.5)
            caps.append((math.sqrt(2.0 * cfg.sight_decel_mps2 * seen), "short view of the lane"))
            span = cfg.lane_good_confidence - cfg.lane_min_confidence
            trust = min(max((lane.lane.confidence - cfg.lane_min_confidence) / span, 0.0), 1.0)
            caps.append((limit * (0.5 + 0.5 * trust), "unsure about the lane"))
        if light.decision is LightDecision.CAUTION:
            caps.append((cfg.light_caution_speed_mps, "traffic light, colour unclear"))
        elif light.decision is LightDecision.CREEP:
            caps.append((cfg.creep_speed_mps, "traffic light no longer visible, creeping"))
        return caps

    def _pedestrian_caps(self, ahead: list[Obstacle], s_now: float) -> list[tuple[float, str]]:
        """Pass people at the kerb slowly enough to stop if one steps out.

        From 12.5 m/s, one second of doubt plus braking takes 22 m; from 8 m/s
        it takes 12 m. Seeing the first step early is hard, driving slower is not.
        """
        cfg = self._cfg
        caps = []
        for o in ahead:
            clearance = abs(o.across.x) - o.half_width_m - cfg.ego_width_m / 2.0
            gap = self._gap(o, s_now)
            if o.kind == CLASS_PEDESTRIAN and clearance < cfg.pedestrian_caution_clearance_m:
                speed = math.sqrt(cfg.pedestrian_caution_speed_mps ** 2
                                  + 2.0 * cfg.comfort_decel_mps2 * max(gap - 10.0, 0.0))
                caps.append((speed, "pedestrian near the road"))
        return caps

    # --- rules -------------------------------------------------------------- #

    def _lane_rule(self, lane: LaneMemory, speed: float) -> list[Proposal]:
        """Blind: carry on briefly, then slow down in proportion, then stop."""
        cfg = self._cfg
        if lane.lane is not None and lane.blind_s <= cfg.lane_blind_ok_s:
            return []
        span = cfg.lane_blind_stop_s - cfg.lane_blind_ok_s
        left = min(1.0 - (lane.blind_s - cfg.lane_blind_ok_s) / span,
                   1.0 - lane.blind_m / cfg.lane_blind_stop_m)
        if lane.lane is None or left <= 0.0:
            return [Proposal(-cfg.comfort_decel_mps2, Mode.LOST, "no lane: stopping")]
        accel = cfg.speed_kp * (cfg.max_speed_mps * left - speed)
        return [Proposal(max(accel, -cfg.comfort_decel_mps2), Mode.LOST,
                         f"no lane for {lane.blind_s:.1f} s")]

    def _sign_rules(self, stop_sign: StopSignRule, light: TrafficLightRule, s_now: float,
                    speed: float) -> list[Proposal]:
        proposals = []
        if stop_sign.state is not StopSignState.CLEAR:
            waiting = stop_sign.state is StopSignState.WAITING
            distance = 0.0 if waiting else stop_sign.distance_to_stop(s_now)
            reason = "waiting at stop sign" if waiting else f"stop sign, {max(distance, 0):.0f} m"
            proposals.append(self._stop_at(distance, speed, reason))
        elif stop_sign.suspected:
            distance = stop_sign.distance_to_stop(s_now)
            maybe = self._stop_at(distance, speed, f"stop sign? {max(distance, 0):.0f} m")
            gentle = max(maybe.accel_mps2, -self._cfg.comfort_decel_mps2)
            proposals.append(Proposal(gentle, maybe.mode, maybe.reason))
        if light.decision is LightDecision.STOP:
            distance = light.distance_to_stop(s_now)
            proposals.append(self._stop_at(
                distance, speed, f"{light.colour} light, {max(distance, 0):.0f} m"))
        return proposals

    def _clearance_rules(self, clearance: ClearanceGuard, ahead: list[Obstacle], s_now: float,
                         speed: float) -> list[Proposal]:
        """Do not trust missing detections at low speed; see clearance.py."""
        cfg = self._cfg
        if clearance.creeping:
            accel = cfg.speed_kp * (cfg.clearance_creep_mps - speed)
            return [Proposal(accel, Mode.CRUISE, "creeping, road ahead still not clear")]
        proposals = []
        hold_gap = clearance.hold_gap(s_now)
        if hold_gap is not None:
            proposals.append(self._stop_at(hold_gap - cfg.idm_min_gap_m, speed,
                                           "waiting until the road ahead is clear"))
        room = clearance.room(ahead, s_now)
        if room is not None:
            stop = self._stop_at(room, speed, f"road ahead not clear, {max(room, 0):.0f} m")
            proposals.append(Proposal(max(stop.accel_mps2, -cfg.clearance_max_decel_mps2),
                                      stop.mode, stop.reason))
        return proposals

    def _obstacle_rules(self, ahead: list[Obstacle], s_now: float, speed: float) -> list[Proposal]:
        cfg = self._cfg
        proposals = []
        for o in ahead:
            gap = self._gap(o, s_now)
            if o.kind == CLASS_PEDESTRIAN:
                o.yielding = self._pedestrian_conflict(o, gap, speed)
                if o.yielding:
                    where = "on the road" if o.in_corridor else "about to cross"
                    proposals.append(self._stop_at(gap - cfg.pedestrian_gap_m, speed,
                                                   f"pedestrian {where}, {gap:.0f} m"))
            elif o.in_corridor and not o.oncoming:      # nobody follows an oncoming car
                # The free-road part of IDM is left out (infinite desired speed):
                # reaching the target speed is the PI controller's job.
                accel = idm_accel(speed, math.inf, gap, max(o.along.v, 0.0), cfg)
                proposals.append(Proposal(max(accel, -cfg.max_follow_decel_mps2), Mode.FOLLOW,
                                          f"{o.kind} ahead, {gap:.0f} m"))
        return proposals

    def _pedestrian_conflict(self, person: Obstacle, gap: float, speed: float) -> bool:
        """In our corridor, or walking into it before we have gone past.

        The sideways speed must exceed its own uncertainty: a person waiting at
        the kerb seems to sway by a few decimetres because the distance does.
        """
        cfg = self._cfg
        if person.in_corridor:
            return True
        offset, rate = person.across.x, person.across.v
        doubt = 0.0 if person.yielding else person.across.velocity_sigma
        if offset * rate >= 0.0 or abs(rate) - doubt < cfg.pedestrian_min_speed_mps:
            return False                     # walking away, or standing
        edge = cfg.ego_width_m / 2.0 + person.half_width_m + cfg.pedestrian_margin_m
        enters_in = (abs(offset) - edge) / abs(rate)
        we_pass_in = (gap + 5.0) / max(speed, 1.0)       # +5 m: our own length
        # Slowing down makes us pass later, so a decision to yield reinforces
        # itself instead of flickering.
        return enters_in < min(cfg.pedestrian_horizon_s,
                               we_pass_in + cfg.pedestrian_time_margin_s)

    def _emergency_rule(self, ahead: list[Obstacle], s_now: float, speed: float) -> Proposal | None:
        """Full brake when only hard braking can still avoid the collision.

        Two measures: the time left at the current closing speed (TTC), and the
        deceleration needed to cancel it in the gap left. Released only when the
        danger is clearly over, not when it drops just below the threshold.

        Oncoming vehicles pass within 2 m of our lane all day, at 25 m/s relative
        speed, where a box that lags one frame is a metre off. A real head-on
        course shows for longer than that, so it must persist before we react.
        """
        cfg = self._cfg
        worst, reason = 0.0, ""
        for o in ahead:
            if not (o.in_corridor or o.yielding):
                continue
            if o.oncoming and o.corridor_s < cfg.oncoming_persist_s:
                continue
            gap = max(self._gap(o, s_now), 0.1)
            closing = speed - max(o.along.v, 0.0)
            if closing < 0.5:
                continue
            needed = required_decel(closing, gap - cfg.emergency_min_gap_m)
            if gap / closing < cfg.emergency_ttc_s:
                needed = max(needed, cfg.emergency_decel_mps2)
            if needed > worst:
                worst, reason = needed, f"{o.kind} at {gap:.0f} m, closing {closing:.0f} m/s"
        if speed < cfg.standstill_mps:
            self._emergency = False
        elif self._emergency:
            self._emergency = worst > cfg.emergency_release_decel_mps2
        else:
            self._emergency = worst >= cfg.emergency_decel_mps2 and speed > 1.0
        if not self._emergency:
            return None
        return Proposal(-cfg.max_brake_mps2, Mode.EMERGENCY, reason)

    # --- helpers ------------------------------------------------------------ #

    def _gap(self, o: Obstacle, s_now: float) -> float:
        """Bumper-to-object gap, shortened when the distance is uncertain."""
        cfg = self._cfg
        return (o.along.x - s_now - cfg.camera_to_bumper_m
                - cfg.obstacle_safety_sigmas * o.along.sigma)

    def _stop_at(self, distance: float, speed: float, reason: str) -> Proposal:
        accel = stop_accel(speed, distance, self._cfg.comfort_decel_mps2)
        return Proposal(max(accel, -self._cfg.max_brake_mps2), Mode.STOPPING, reason)

    def _stand_still(self, winner: Proposal, speed: float) -> Proposal:
        """Standing: stay put until a rule clearly allows driving off."""
        # In front of a line, distance errors alone must not make us inch ahead.
        restart_accel = 1.5 if winner.mode is Mode.STOPPING else 0.6
        if speed < self._cfg.standstill_mps and winner.accel_mps2 < restart_accel:
            return Proposal(min(winner.accel_mps2, 0.0), Mode.STOPPED, winner.reason)
        return winner

    def _debounce(self, wanted: Mode, dt: float) -> Mode:
        """Suppress cruise/follow flicker; everything else switches at once."""
        calm = (Mode.CRUISE, Mode.FOLLOW)
        if wanted is self._mode or wanted not in calm or self._mode not in calm:
            self._mode, self._pending_s = wanted, 0.0
        else:
            self._pending_s += dt
            if self._pending_s >= self.MODE_DEBOUNCE_S:
                self._mode, self._pending_s = wanted, 0.0
        return self._mode
