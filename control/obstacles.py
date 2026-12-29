"""Tracks of road users, expressed along our own lane.

Perception gives a noisy distance per frame. Here every road user gets a small
Kalman filter in *road coordinates*: ``s`` is a position on our odometer (our
reading plus the distance ahead) and ``offset`` is sideways from the centre of
our lane. In that frame a parked car stands still, our own motion drops out of
the filter, and the estimated velocity is the object's true speed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from control.config import ControlConfig
from perception.types import (CLASS_CAR, CLASS_CYCLIST, CLASS_PEDESTRIAN, CLASS_TRUCK,
                              ROAD_USER_CLASSES, EgoLane, Track)

HALF_WIDTH_M = {CLASS_CAR: 0.9, CLASS_TRUCK: 1.25, CLASS_CYCLIST: 0.4, CLASS_PEDESTRIAN: 0.3}
# How hard each kind can change its motion (m/s^2): along the road, sideways.
AGILITY = {CLASS_CAR: (3.0, 0.4), CLASS_TRUCK: (2.0, 0.3),
           CLASS_CYCLIST: (1.5, 0.8), CLASS_PEDESTRIAN: (0.7, 2.0)}
_EDGE_PX = 4        # a box this close to the picture's border is cut off


class PositionVelocityFilter:
    """Kalman filter for one coordinate with (nearly) constant velocity."""

    def __init__(self, position: float, sigma: float, velocity: float, velocity_sigma: float) -> None:
        self.x = position
        self.v = velocity
        self._pxx, self._pxv, self._pvv = sigma ** 2, 0.0, velocity_sigma ** 2

    @property
    def sigma(self) -> float:
        return math.sqrt(self._pxx)

    @property
    def velocity_sigma(self) -> float:
        return math.sqrt(self._pvv)

    def predict(self, dt: float, accel_sigma: float) -> None:
        """x += v dt; uncertainty grows as if a random force had been acting."""
        q = accel_sigma ** 2
        self.x += self.v * dt
        self._pxx += dt * (2.0 * self._pxv + dt * self._pvv) + q * dt ** 3 / 3.0
        self._pxv += dt * self._pvv + q * dt ** 2 / 2.0
        self._pvv += q * dt

    def update(self, measured: float, sigma: float) -> None:
        """Move towards the measurement by how much we trust it over ourselves."""
        innovation_var = self._pxx + sigma ** 2
        kx, kv = self._pxx / innovation_var, self._pxv / innovation_var
        error = measured - self.x
        self.x += kx * error
        self.v += kv * error
        self._pvv -= kv * self._pxv
        self._pxv *= 1.0 - kx
        self._pxx *= 1.0 - kx


@dataclass
class Obstacle:
    """One road user, relative to our lane."""

    kind: str
    along: PositionVelocityFilter      # odometer position (m), speed (m/s)
    across: PositionVelocityFilter     # offset from lane centre, + = left
    hits: int = 1
    unseen_s: float = 0.0
    in_corridor: bool = False
    corridor_s: float = 0.0            # how long it has been there without a break
    yielding: bool = False             # we are giving way to this pedestrian
    ids: set[int] = field(default_factory=set)

    @property
    def oncoming(self) -> bool:
        """Clearly driving towards us."""
        return self.along.v + self.along.velocity_sigma < -1.0

    @property
    def half_width_m(self) -> float:
        return HALF_WIDTH_M[self.kind]


class ObstacleTracker:
    """Keeps ``obstacles`` alive through flicker and changing track ids."""

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self.obstacles: list[Obstacle] = []

    def predict(self, dt: float) -> None:
        for o in self.obstacles:
            along, across = AGILITY[o.kind]
            o.along.predict(dt, along)
            o.across.predict(dt, across)
            o.unseen_s += dt
        self.obstacles = [o for o in self.obstacles if o.unseen_s <= self._cfg.obstacle_memory_s]

    def update(self, tracks: list[Track], lane: EgoLane, s_image: float, speed_mps: float,
               image_width: int) -> None:
        """Fuse detections. ``s_image`` is the odometer when the image was taken,
        and ``lane`` must be given in the vehicle frame of that same moment.
        """
        known = {i for o in self.obstacles for i in o.ids}
        # Known ids first, so that a new id cannot steal a visible obstacle.
        for track in sorted(tracks, key=lambda t: t.track_id not in known):
            if (track.class_name not in ROAD_USER_CLASSES or track.time_since_update > 0
                    or not track.distance_m or track.lateral_m is None):
                continue
            lateral, cut_off = self._lateral(track, image_width)
            self._fuse(track, lateral, cut_off, lane, s_image, speed_mps)

    def refresh_corridor(self, s_now: float, dt: float) -> None:
        """Decide who is in our way, with hysteresis so nobody flickers in and out."""
        cfg = self._cfg
        for o in self.obstacles:
            if o.kind == CLASS_PEDESTRIAN:
                margin = cfg.pedestrian_margin_m
            else:
                # Vehicles in the next lane are everyday life, so be sure before
                # braking for one. For people, the doubt counts the other way.
                margin = cfg.corridor_margin_m - (0.0 if o.in_corridor else o.across.sigma)
            if o.in_corridor:
                margin += cfg.corridor_hysteresis_m
            clearance = abs(o.across.x) - o.half_width_m - cfg.ego_width_m / 2.0
            o.in_corridor = clearance < margin and o.along.x > s_now
            o.corridor_s = o.corridor_s + dt if o.in_corridor else 0.0

    def confirmed(self, s_now: float) -> list[Obstacle]:
        """Obstacles ahead that were seen often enough to be believed."""
        cfg = self._cfg
        result = []
        for o in self.obstacles:
            distance = o.along.x - s_now
            near = distance < cfg.obstacle_near_m
            needed = cfg.obstacle_confirm_hits_near if near else cfg.obstacle_confirm_hits
            if distance > 0.0 and o.hits >= needed:
                result.append(o)
        return result

    def _lateral(self, track: Track, image_width: int) -> tuple[float, bool]:
        """Sideways position of the object's middle, and whether it is cut off.

        A box cut off by the picture's edge has its middle too far inside: a car
        passing us in the next lane would seem to swerve into ours. Then we
        start from the edge that is visible and add half a typical width. That
        is right for a short car. For a long one the visible edge is its far
        end, so the result still lies too close to us (see ``_fuse``).
        """
        d, lateral = track.distance_m, track.lateral_m
        assert d is not None and lateral is not None
        x1, _, x2, _ = track.bbox
        cut_left, cut_right = x1 <= _EDGE_PX, x2 >= image_width - _EDGE_PX
        if cut_left == cut_right:
            return lateral, False
        inner = x2 if cut_left else x1
        focal = self._cfg.camera_focal_ratio * image_width
        edge = d * (image_width / 2.0 - inner) / focal
        half = HALF_WIDTH_M[track.class_name]
        return (edge + half if cut_left else edge - half), True

    def _fuse(self, track: Track, lateral: float, cut_off: bool, lane: EgoLane,
              s_image: float, ego_speed: float) -> None:
        cfg = self._cfg
        kind = track.class_name
        d = track.distance_m
        assert d is not None
        s = s_image + d
        offset = lateral - lane.y_at(d)
        sigma_s = cfg.distance_noise_floor_m + cfg.distance_noise_ratio * d
        # An error dc2 in the lane's curvature term moves its centre by dc2 * d^2,
        # so "which lane is that far car in?" is a vague question.
        sigma_y = (cfg.lateral_noise_floor_m + cfg.lateral_noise_ratio * abs(lateral)
                   + cfg.lane_curvature_noise * d * d)
        found = self._match(track, s, offset, sigma_s)
        if found is None:
            speed, speed_sigma = self._speed_prior(track, ego_speed)
            self.obstacles.append(Obstacle(
                kind=kind,
                along=PositionVelocityFilter(s, sigma_s, speed, speed_sigma),
                # Vehicles keep to their lanes; people go where they like.
                across=PositionVelocityFilter(offset, sigma_y, 0.0,
                                              1.0 if kind == CLASS_PEDESTRIAN else 0.3),
                ids={track.track_id}))
            return
        found.ids.add(track.track_id)
        found.kind = kind
        if found.unseen_s > 0.0:       # one hit per image, even with double boxes
            found.hits += 1
        found.unseen_s = 0.0
        found.along.update(s, sigma_s)
        if cut_off and kind != CLASS_PEDESTRIAN:
            # We measured its lane while we could see all of it. The cut-off
            # estimate can only be too close to us, so keep what we know.
            return
        # A camera measures bearing well and range badly. lateral = range * bearing
        # inherits the range noise, and a person at the kerb would appear to
        # sway; bearing times the *filtered* range is far steadier.
        d_filtered = max(found.along.x - s_image, 0.5)
        found.across.update(lateral / d * d_filtered - lane.y_at(d_filtered), sigma_y)

    @staticmethod
    def _speed_prior(track: Track, ego_speed: float) -> tuple[float, float]:
        """First guess (mean, sigma) of an object's own speed along the road."""
        if track.class_name == CLASS_PEDESTRIAN:
            return 0.0, 1.0
        if track.rel_speed_mps is not None:
            return max(0.0, ego_speed + track.rel_speed_mps), 4.0
        return 0.5 * ego_speed, 6.0        # anything from parked to our own pace

    def _match(self, track: Track, s: float, offset: float, sigma_s: float) -> Obstacle | None:
        """Same id, or a lost obstacle of the same type at about the same place."""
        person = track.class_name == CLASS_PEDESTRIAN
        for o in self.obstacles:
            if track.track_id in o.ids and (o.kind == CLASS_PEDESTRIAN) == person:
                return o
        lost = [o for o in self.obstacles
                if o.unseen_s > 0.0 and (o.kind == CLASS_PEDESTRIAN) == person
                and abs(o.along.x - s) < 2.0 * sigma_s and abs(o.across.x - offset) < 1.5]
        return min(lost, key=lambda o: abs(o.along.x - s), default=None)
