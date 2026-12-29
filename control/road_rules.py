"""Stop signs, traffic lights and speed limits: small explicit state machines.

All of them share one idea. A sign is fixed to the road, so once its position
on our odometer is known, its distance is known for ever, even after it leaves
the picture. For a stop sign that happens several metres *before* the line.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeVar

from control.config import ControlConfig
from control.longitudinal import required_decel
from perception.types import BBox, EgoLane, TrafficLight, TrafficSign


class RoadPoint:
    """Kalman filter for a fixed position on the odometer.

    Range errors grow with range, so later (closer) sightings count for more.
    The variance has a floor: successive errors are alike (same wrong assumed
    size), so averaging a hundred of them does not make them a tenth as large.
    """

    def __init__(self, s: float, sigma: float) -> None:
        self.s = s
        self._var = sigma ** 2

    def update(self, s: float, sigma: float) -> None:
        var = sigma ** 2
        gain = self._var / (self._var + var)
        self.s += gain * (s - self.s)
        self._var = max(self._var * (1.0 - gain), 0.25 * var)


Sighted = TypeVar("Sighted", TrafficSign, TrafficLight)


class NewSightings:
    """Lets every sighting through exactly once.

    The sign networks do not run on every image, and the pipeline repeats their
    last result in between. Counting the copies would turn one look into several
    independent witnesses, all of them claiming an outdated distance.
    """

    def __init__(self) -> None:
        self._until = -math.inf

    def take(self, items: Sequence[Sighted], image_t: float) -> list[tuple[float, list[Sighted]]]:
        """New items grouped by the time they were really seen, oldest first.

        Without ``seen_at_s`` an item is taken to be as new as its image.
        """
        groups: dict[float, list[Sighted]] = defaultdict(list)
        for item in items:
            t = image_t if item.seen_at_s is None else item.seen_at_s
            if t > self._until:
                groups[t].append(item)
        if groups:
            self._until = max(groups)
        return sorted(groups.items())


def offset_from_lane(bbox: BBox, distance_m: float, image_width: int,
                     lane: EgoLane | None, cfg: ControlConfig) -> float:
    """Sideways distance (m, + = left) of an object from our lane centre.

    Signs come without a lateral position, but bearing * distance gives one.
    """
    centre = (bbox[0] + bbox[2]) / 2.0
    lateral = distance_m * (image_width / 2.0 - centre) / (cfg.camera_focal_ratio * image_width)
    if lane is None:
        return lateral
    return lateral - lane.y_at(min(distance_m, lane.x_max_m))


class StopSignState(str, Enum):
    CLEAR = "clear"                # nothing to stop for
    APPROACHING = "approaching"    # believed; braking towards the line
    WAITING = "waiting"            # standing at the line, counting


class StopSignRule:
    """CLEAR -> APPROACHING -> WAITING -> CLEAR, once per sign."""

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self.state = StopSignState.CLEAR
        self._point: RoadPoint | None = None
        self._hits = 0
        self._unseen_s = 0.0
        self._waited_s = 0.0
        self._handled_s = -math.inf      # odometer position of the last sign obeyed

    def observe(self, signs: list[TrafficSign], s_image: float, image_width: int,
                lane: EgoLane | None) -> None:
        """Add the sightings of one image."""
        cfg = self._cfg
        if self.state is StopSignState.WAITING:
            return
        mine = [z for z in signs if z.kind == "stop" and z.distance_m is not None
                and abs(offset_from_lane(z.bbox, z.distance_m, image_width, lane, cfg))
                <= cfg.sign_max_lateral_m
                # The sign we just obeyed is still in view when we pull away.
                and s_image + z.distance_m - self._handled_s > cfg.stop_sign_same_m]
        if not mine:
            return
        nearest = min(z.distance_m for z in mine)
        sigma = cfg.distance_noise_floor_m + cfg.sign_noise_ratio * nearest
        if self._point is None:
            self._point = RoadPoint(s_image + nearest, sigma)
        else:
            self._point.update(s_image + nearest, sigma)
        self._hits += 1
        self._unseen_s = 0.0
        if self._hits >= cfg.stop_sign_min_hits:
            self.state = StopSignState.APPROACHING

    def advance(self, s_now: float, speed_mps: float, dt: float) -> None:
        """Let time pass and change state."""
        cfg = self._cfg
        self._unseen_s += dt
        if self.state is StopSignState.CLEAR:
            if self._unseen_s > cfg.sign_forget_s:
                self._point, self._hits = None, 0
        elif self.state is StopSignState.APPROACHING:
            remaining = self.distance_to_stop(s_now)
            if speed_mps < cfg.standstill_mps and remaining < cfg.stop_reached_m:
                self.state, self._waited_s = StopSignState.WAITING, 0.0
            elif remaining < -cfg.stop_sign_same_m / 2.0:
                self._finish()              # confirmed far too late; it is behind us
        else:
            self._waited_s += dt
            if self._waited_s >= cfg.stop_sign_wait_s:
                self._finish()

    @property
    def suspected(self) -> bool:
        """Seen, but not often enough yet. Waiting idly for the next look would
        cost 4 m at 48 km/h and three looks per second, so we ease off already."""
        return (self.state is StopSignState.CLEAR and self._point is not None
                and self._unseen_s <= self._cfg.stop_sign_suspect_s)

    def distance_to_stop(self, s_now: float) -> float:
        """How far the front bumper still is from where it should stop."""
        assert self._point is not None
        cfg = self._cfg
        return (self._point.s - s_now - cfg.camera_to_bumper_m
                - cfg.stop_sign_beyond_line_m - cfg.line_margin_m)

    @property
    def position_s(self) -> float:
        """Odometer position of the sign."""
        assert self._point is not None
        return self._point.s

    def _finish(self) -> None:
        assert self._point is not None
        self._handled_s = self._point.s
        self._point, self._hits = None, 0
        self.state = StopSignState.CLEAR


class LightDecision(str, Enum):
    NONE = "none"          # no light, or green
    CAUTION = "caution"    # a light is there, but we do not know its state
    STOP = "stop"
    CREEP = "creep"        # stood for long without seeing it: leave slowly


class TrafficLightRule:
    """Tracks the next light and decides whether to stop for it.

    Colour is decided by accumulated evidence that fades with time, so a single
    misread frame changes nothing. A decided colour is kept while the light is
    out of sight: close to the line it is above the picture, and "I cannot see
    it any more" must not turn red into go.
    """

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self._point: RoadPoint | None = None
        self._evidence: dict[str, float] = defaultdict(float)
        self.colour = "unknown"
        self.decision = LightDecision.NONE
        self._unseen_s = 0.0
        self._stood_blind_s = 0.0

    def observe(self, lights: list[TrafficLight], s_image: float, image_width: int,
                lane: EgoLane | None) -> None:
        """Add the sightings of one image."""
        cfg = self._cfg
        mine = [z for z in lights if z.distance_m is not None
                and abs(offset_from_lane(z.bbox, z.distance_m, image_width, lane, cfg))
                <= cfg.light_max_lateral_m]
        if not mine:
            return
        nearest = min(z.distance_m for z in mine)
        if self._point is not None:
            # Keep to the light we already follow if it is among these; a
            # second junction behind it must wait its turn.
            expected = self._point.s - s_image
            nearest = min((z.distance_m for z in mine), key=lambda d: abs(d - expected))
            if abs(nearest - expected) > max(8.0, 0.4 * expected):
                return
        sigma = cfg.distance_noise_floor_m + cfg.sign_noise_ratio * nearest
        if self._point is None:
            self._point = RoadPoint(s_image + nearest, sigma)
        else:
            self._point.update(s_image + nearest, sigma)
        self._unseen_s = 0.0
        # Heads at the same distance belong to the same junction; all of them vote.
        for z in mine:
            if z.state != "unknown" and abs(z.distance_m - nearest) < max(5.0, 0.25 * nearest):
                self._evidence[z.state] += z.confidence
        best = max(self._evidence, key=self._evidence.__getitem__, default="unknown")
        if self._evidence[best] >= cfg.light_confirm_evidence:
            self.colour = best

    def advance(self, s_now: float, speed_mps: float, dt: float) -> None:
        """Let time pass and decide."""
        cfg = self._cfg
        self._unseen_s += dt
        fade = math.exp(-dt / cfg.light_evidence_tau_s)
        for state in self._evidence:
            self._evidence[state] *= fade
        if self._point is None:
            return
        remaining = self.distance_to_stop(s_now)
        passed = self._point.s < s_now - 1.0
        never_sure = self.colour == "unknown" and self._unseen_s > cfg.sign_forget_s
        if passed or never_sure:
            self._forget()
            return
        self.decision = self._decide(remaining, speed_mps, dt)

    def distance_to_stop(self, s_now: float) -> float:
        """How far the front bumper still is from where it should stop."""
        assert self._point is not None
        cfg = self._cfg
        return (self._point.s - s_now - cfg.camera_to_bumper_m
                - cfg.light_beyond_line_m - cfg.line_margin_m)

    def _decide(self, remaining: float, speed: float, dt: float) -> LightDecision:
        cfg = self._cfg
        if self.colour == "green":
            unsure = self._unseen_s > cfg.light_unseen_caution_s and remaining > 0.0
            return LightDecision.CAUTION if unsure else LightDecision.NONE
        if self.colour == "unknown":
            return LightDecision.CAUTION
        if self.decision is LightDecision.CREEP:
            return LightDecision.CREEP

        if self.decision is LightDecision.STOP:
            # Once stopping we do not change our mind: only green releases us,
            # or a long wait in front of a light that is no longer visible.
            waiting = speed < cfg.standstill_mps and self._unseen_s > cfg.light_unseen_caution_s
            self._stood_blind_s = self._stood_blind_s + dt if waiting else 0.0
            return LightDecision.CREEP if self._stood_blind_s > cfg.light_deadlock_s \
                else LightDecision.STOP

        # The dilemma zone: braking so late that we end up standing in the
        # junction is worse than driving through it.
        limit = (cfg.light_max_red_decel_mps2 if self.colour == "red"
                 else cfg.light_max_yellow_decel_mps2)
        can_stop = remaining > 0.0 and required_decel(speed, remaining) <= limit
        return LightDecision.STOP if can_stop else LightDecision.NONE

    def _forget(self) -> None:
        self._point = None
        self._evidence.clear()
        self.colour = "unknown"
        self.decision = LightDecision.NONE
        self._stood_blind_s = 0.0


@dataclass
class _LimitSign:
    """One speed limit sign and the values read from it so far."""

    point: RoadPoint
    votes: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    unseen_s: float = 0.0


class SpeedLimitRule:
    """Remembers the limit from the last sign passed.

    The classifier may misread a 30 as an 80 in some frames, so the frames vote
    and a value needs a clear majority before it counts. Votes are weighted by
    how well the sign could be read. The pixels it covers shrink with distance
    squared, and below some 20 pixels mistakes are not random but the same every
    time, so counting them proves little: we square once more, and a reading at
    30 m counts 1/16 of one at 15 m. Signs that are
    clearly apart on the road vote separately.
    """

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self.limit_kmh = config.default_speed_limit_kmh
        self._signs: list[_LimitSign] = []

    def observe(self, signs: list[TrafficSign], s_image: float, image_width: int,
                lane: EgoLane | None) -> None:
        """Add the sightings of one image."""
        cfg = self._cfg
        for z in signs:
            if (z.kind != "speed_limit" or z.speed_limit_kmh is None or z.distance_m is None
                    or abs(offset_from_lane(z.bbox, z.distance_m, image_width, lane, cfg))
                    > cfg.sign_max_lateral_m):
                continue
            s = s_image + z.distance_m
            sigma = cfg.distance_noise_floor_m + cfg.sign_noise_ratio * z.distance_m
            sign = self._nearest(s, z.distance_m)
            if sign is None:
                sign = _LimitSign(RoadPoint(s, sigma))
                self._signs.append(sign)
            else:
                sign.point.update(s, sigma)
            sharpness = min(1.0, (cfg.limit_full_vote_m / max(z.distance_m, 1.0)) ** 4)
            sign.votes[z.speed_limit_kmh] += z.confidence * sharpness
            sign.unseen_s = 0.0

    def advance(self, s_now: float, dt: float) -> None:
        """Adopt each new limit when we reach its sign."""
        waiting = []
        for sign in sorted(self._signs, key=lambda z: z.point.s):
            sign.unseen_s += dt
            winner = self._winner(sign)
            if s_now >= sign.point.s:
                if winner is not None:
                    self.limit_kmh = float(winner)
            elif winner is not None or sign.unseen_s <= self._cfg.sign_forget_s:
                waiting.append(sign)
        self._signs = waiting

    def allowed_speed(self, s_now: float) -> float:
        """Current limit (m/s), already easing down towards lower ones ahead."""
        allowed = self.limit_kmh / 3.6
        for sign in self._signs:
            winner = self._winner(sign)
            if winner is not None:
                distance = max(0.0, sign.point.s - s_now)
                allowed = min(allowed, math.sqrt(
                    (winner / 3.6) ** 2 + 2.0 * self._cfg.comfort_decel_mps2 * distance))
        return allowed

    def _nearest(self, s: float, distance_m: float) -> _LimitSign | None:
        """The known sign this reading belongs to; range errors grow with range."""
        cfg = self._cfg
        gate = max(cfg.limit_same_sign_m, cfg.limit_same_sign_ratio * distance_m)
        near = [z for z in self._signs if abs(z.point.s - s) < gate]
        return min(near, key=lambda z: abs(z.point.s - s), default=None)

    def _winner(self, sign: _LimitSign) -> int | None:
        ranked = sorted(sign.votes.items(), key=lambda kv: -kv[1])
        if not ranked or ranked[0][1] < self._cfg.limit_min_votes:
            return None
        if len(ranked) > 1 and ranked[0][1] < self._cfg.limit_vote_ratio * ranked[1][1]:
            return None
        return ranked[0][0]
