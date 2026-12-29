"""Judging a drive from the game's ground truth. Never used while driving."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field

from control.config import ControlConfig

_CFG = ControlConfig()
_SPEEDING_TOLERANCE = 1.05       # 5 %, about what a speedometer is allowed
_STOP_WINDOW_M = 8.0             # a stop counts within this distance of the line
_STANDING_MPS = 0.3


@dataclass
class DriveScore:
    """Result of one episode. Distances in metres, times in seconds."""

    scenario: str
    seed: int
    perception: str
    signs: bool = True                     # was sign reading switched on?
    perception_every: int = 1              # networks ran on every n-th frame
    weights: str = ""                      # fingerprint of the weight files used
    code: str = ""                         # version of the code, see evaluate_driving.py
    wall_s: float = 0.0                    # real time the run took
    ended_by: str = ""                     # "finished", "collision", "stuck", "time limit"
    completion: float = 0.0                # share of the route driven
    duration_s: float = 0.0
    mean_speed_mps: float = 0.0
    lateral_rms_m: float = 0.0
    lateral_max_m: float = 0.0
    out_of_lane_s: float = 0.0             # a wheel over the lane line
    collisions: int = 0
    stop_signs: int = 0                    # passed
    stop_sign_violations: int = 0          # ...without stopping
    lights: int = 0
    red_light_violations: int = 0
    speeding_s: float = 0.0
    max_over_limit_kmh: float = 0.0
    jerk_rms_mps3: float = 0.0
    max_decel_mps2: float = 0.0
    emergency_brakes: int = 0
    lane_unseen_share: float = 0.0         # images without a usable ego lane
    perception_ms: float = 0.0             # mean per image
    mode_share: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


class Scorer:
    """Feed it every step in order, then call ``result``."""

    def __init__(self, scenario: str, seed: int, perception: str) -> None:
        self._score = DriveScore(scenario, seed, perception)
        self._t: list[float] = []
        self._v: list[float] = []
        self._offsets: list[float] = []
        self._modes: list[str] = []
        self._perception_s: list[float] = []
        self._unseen = 0
        self._stopped_for_line = False
        self._previous_gt: dict | None = None
        self._progress = (0.0, 0.0)        # (start, latest)
        self._length = 1.0

    def add(self, gt: dict, speed_mps: float, t: float, mode: str,
            lane_seen: bool, perception_s: float) -> None:
        """Record one step."""
        score = self._score
        dt = t - self._t[-1] if self._t else 0.0
        self._t.append(t)
        self._v.append(speed_mps)
        self._modes.append(mode)
        self._unseen += not lane_seen
        if perception_s > 1e-3:            # skipped images take no time
            self._perception_s.append(perception_s)

        offset = gt["lateral_offset_m"]
        self._offsets.append(offset)
        if abs(offset) + _CFG.ego_width_m / 2.0 > gt["lane_width_m"] / 2.0:
            score.out_of_lane_s += dt

        limit = gt["speed_limit_kmh"] / 3.6
        score.max_over_limit_kmh = max(score.max_over_limit_kmh, 3.6 * (speed_mps - limit))
        if speed_mps > limit * _SPEEDING_TOLERANCE:
            score.speeding_s += dt

        self._judge_lines(gt, speed_mps)
        if gt["collision"]:
            score.collisions = 1           # the game ends the episode
        start = self._progress[0] if self._previous_gt else gt["route_progress_m"]
        self._progress = (start, gt["route_progress_m"])
        self._length = gt["route_length_m"]
        self._previous_gt = gt

    def _judge_lines(self, gt: dict, speed: float) -> None:
        """Was the last stop line crossed legally? Distances are from the camera,
        which sits about above the front wheels."""
        distance, before = gt["next_stop_line_m"], self._previous_gt
        if distance is not None and distance < _STOP_WINDOW_M and speed < _STANDING_MPS:
            self._stopped_for_line = True
        if before is None or before["next_stop_line_m"] is None:
            return
        crossed = distance is None or distance > before["next_stop_line_m"] + 5.0
        if not crossed:
            return
        if before["next_stop_kind"] == "stop_sign":
            self._score.stop_signs += 1
            self._score.stop_sign_violations += not self._stopped_for_line
        elif before["next_stop_kind"] == "light":
            self._score.lights += 1
            self._score.red_light_violations += before["light_state"] == "red"
        self._stopped_for_line = False

    def result(self, ended_by: str) -> DriveScore:
        """Summary of everything recorded."""
        score, n = self._score, len(self._t)
        if n < 3:
            raise ValueError("too few steps to score")
        score.ended_by = ended_by
        start, latest = self._progress
        score.completion = min(1.0, max(0.0, (latest - start) / (self._length - start)))
        score.duration_s = self._t[-1] - self._t[0]
        score.mean_speed_mps = sum(self._v) / n
        score.lateral_rms_m = math.sqrt(sum(o * o for o in self._offsets) / n)
        score.lateral_max_m = max(abs(o) for o in self._offsets)
        steps = [max(b - a, 1e-3) for a, b in zip(self._t, self._t[1:])]
        accel = [(b - a) / dt for a, b, dt in zip(self._v, self._v[1:], steps)]
        jerk = [(b - a) / dt for a, b, dt in zip(accel, accel[1:], steps)]
        score.jerk_rms_mps3 = math.sqrt(sum(j * j for j in jerk) / len(jerk))
        score.max_decel_mps2 = max(0.0, -min(accel))
        score.emergency_brakes = sum(b == "emergency" != a
                                     for a, b in zip(self._modes, self._modes[1:]))
        score.lane_unseen_share = self._unseen / n
        score.perception_ms = 1000.0 * sum(self._perception_s) / max(1, len(self._perception_s))
        score.mode_share = {k: v / n for k, v in sorted(Counter(self._modes).items())}
        return score
