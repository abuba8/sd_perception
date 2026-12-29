"""A tiny world for testing control without rendering or neural networks.

The road is a list of (length, curvature) pieces. Everything on it is placed by
``s`` (metres along the road) and ``offset`` (metres left of the lane centre).
Each step produces the ``ScenePerception`` an imperfect perception stack would
have made: noisy, flickering, late, and blind outside the camera's view. The
controller therefore meets the same interface and the same trouble as in the
game, thousands of times faster.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from control.config import ControlConfig
from control.controller import DrivingController
from perception.types import (CLASS_CAR, CLASS_PEDESTRIAN, ControlCommand, Detection, EgoLane,
                              EgoState, FreeSpace, ScenePerception, Track, TrafficLight, TrafficSign)

IMAGE_W, IMAGE_H, FOCAL = 640, 480, 502.3
LANE_WIDTH_M = 3.5


@dataclass
class Noise:
    """How imperfect the simulated perception is. Defaults are pessimistic."""

    distance_ratio: float = 0.08       # white noise, share of range
    distance_bias: float = 0.10        # slowly wandering error, share of range
    bearing_rad: float = 0.004
    lane_offset_m: float = 0.08
    lane_heading_rad: float = 0.01
    lane_curvature: float = 0.0015     # 1/m
    lane_dropout: float = 0.05         # chance per frame
    object_dropout: float = 0.15
    id_switch: float = 0.01
    latency_s: float = 0.1

    @classmethod
    def none(cls) -> "Noise":
        return cls(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)


@dataclass
class Actor:
    """A road user. ``motion(t, actor, world, dt)`` moves it; None = parked."""

    s: float
    offset: float = 0.0
    kind: str = CLASS_CAR
    speed: float = 0.0
    motion: Callable[["Actor", "ToyWorld", float], None] | None = None
    track_id: int = 0
    bias: float = 0.0

    @property
    def half_length_m(self) -> float:
        return 0.25 if self.kind == CLASS_PEDESTRIAN else 2.25

    @property
    def half_width_m(self) -> float:
        return 0.3 if self.kind == CLASS_PEDESTRIAN else 0.9


@dataclass
class Sign:
    """A stop sign or speed limit sign at the roadside."""

    s: float
    kind: str = "stop"
    speed_limit_kmh: int | None = None
    offset: float = -3.2
    bias: float = 0.0


@dataclass
class Light:
    """A traffic light. ``state(t)`` gives its colour."""

    s: float
    state: Callable[[float], str]
    offset: float = -3.2
    bias: float = 0.0


@dataclass
class Record:
    """Ground truth of one step, for scoring."""

    t: float
    s: float
    offset: float          # rear axle from lane centre, + = left
    heading_error: float
    speed: float
    accel: float
    steer: float
    mode: str
    reason: str
    gap: float             # to the nearest actor in our path; inf if none
    collided: bool


@dataclass
class ToyWorld:
    """Kinematic bicycle on a road, with actors, signs and lights."""

    road: list[tuple[float, float]]
    actors: list[Actor] = field(default_factory=list)
    signs: list[Sign] = field(default_factory=list)
    lights: list[Light] = field(default_factory=list)
    noise: Noise = field(default_factory=Noise)
    speed: float = 0.0
    start_offset: float = 0.0
    seed: int = 0
    dt: float = 0.1
    lane_visible: Callable[[float], bool] = lambda t: True
    objects_visible: Callable[[float], bool] = lambda t: True
    free_space_works: bool = False     # does segmentation report the road ahead?
    sign_range_m: float = 55.0         # signs and lights are read from here on
    signs_every: int = 1               # looked for on every n-th image; the last
                                       # result is repeated in between, as in the pipeline
    drag: float = 0.03                 # 1/s, unknown to the controller
    steer_lag_s: float = 0.1

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._cfg = ControlConfig()
        self._build_centreline()
        self.t = 0.0
        self.s = 5.0                   # rear axle along the road
        x, y, psi = self.pose_at(self.s)
        self.psi = psi
        self.x = x - self.start_offset * math.sin(psi)
        self.y = y + self.start_offset * math.cos(psi)
        self._wheel = 0.0
        self._frame = 0
        for i, a in enumerate(self.actors):
            a.track_id = i + 1
        self._next_id = len(self.actors) + 1
        self._in_flight: deque[ScenePerception] = deque()
        self._delivered: ScenePerception | None = None
        self._last_look: tuple[list[TrafficSign], list[TrafficLight]] = ([], [])
        self.log: list[Record] = []

    # --- road geometry ------------------------------------------------------ #

    def _build_centreline(self) -> None:
        step = 0.1
        kappa = np.concatenate([np.full(round(length / step), k) for length, k in self.road])
        psi = np.concatenate([[0.0], np.cumsum(kappa) * step])
        mid = (psi[:-1] + psi[1:]) / 2.0
        self._line = np.stack([np.concatenate([[0.0], np.cumsum(np.cos(mid)) * step]),
                               np.concatenate([[0.0], np.cumsum(np.sin(mid)) * step]), psi], axis=1)
        self._grid = np.arange(len(psi)) * step
        self.length = float(self._grid[-1])

    def pose_at(self, s: float) -> tuple[float, float, float]:
        """(x, y, heading) of the lane centre."""
        return tuple(float(np.interp(s, self._grid, self._line[:, k])) for k in range(3))

    def _to_vehicle(self, s: np.ndarray, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Road coordinates -> vehicle frame (origin below the camera)."""
        x, y, psi = (np.interp(s, self._grid, self._line[:, k]) for k in range(3))
        x, y = x - offset * np.sin(psi), y + offset * np.cos(psi)
        cam_x = self.x + self._cfg.camera_to_rear_axle_m * math.cos(self.psi)
        cam_y = self.y + self._cfg.camera_to_rear_axle_m * math.sin(self.psi)
        dx, dy = x - cam_x, y - cam_y
        c, sn = math.cos(self.psi), math.sin(self.psi)
        return c * dx + sn * dy, -sn * dx + c * dy

    # --- simulation --------------------------------------------------------- #

    @property
    def camera_s(self) -> float:
        return self.s + self._cfg.camera_to_rear_axle_m

    @property
    def bumper_s(self) -> float:
        return self.camera_s + self._cfg.camera_to_bumper_m

    def observe(self) -> tuple[ScenePerception, EgoState]:
        """Newest scene that perception has finished, and the speedometer."""
        self._in_flight.append(self._perceive())
        while self._in_flight and self._in_flight[0].timestamp_s <= self.t - self.noise.latency_s + 1e-9:
            self._delivered = self._in_flight.popleft()
        scene = self._delivered or ScenePerception(IMAGE_W, IMAGE_H, timestamp_s=-1.0)
        return scene, EgoState(speed_mps=self.speed, timestamp_s=self.t)

    def step(self, command: ControlCommand) -> None:
        """Move everything by ``dt``."""
        cfg, dt = self._cfg, self.dt
        self._wheel += ((command.steer * cfg.max_wheel_angle_rad - self._wheel)
                        * (1.0 - math.exp(-dt / self.steer_lag_s)))
        accel = (command.throttle * cfg.max_accel_mps2 - command.brake * cfg.max_brake_mps2
                 - self.drag * self.speed)
        new_speed = max(0.0, self.speed + accel * dt)
        accel = (new_speed - self.speed) / dt
        ds = (self.speed + new_speed) / 2.0 * dt
        dpsi = ds * math.tan(self._wheel) / cfg.wheelbase_m
        self.x += ds * math.cos(self.psi + dpsi / 2.0)
        self.y += ds * math.sin(self.psi + dpsi / 2.0)
        self.psi += dpsi
        self.speed = new_speed
        self.t += dt
        offset, heading_error = self._locate(ds)
        for a in self.actors:
            if a.motion is not None:
                a.motion(a, self, dt)
            a.s += a.speed * dt if a.kind != CLASS_PEDESTRIAN else 0.0
        gap = self._gap(offset)
        self.log.append(Record(self.t, self.s, offset, heading_error, self.speed, accel,
                               command.steer, command.mode, command.reason, gap, gap <= 0.0))

    def _locate(self, ds: float) -> tuple[float, float]:
        """Project the rear axle on to the centreline near its last position."""
        near = np.abs(self._grid - (self.s + ds)) < 3.0
        line, grid = self._line[near], self._grid[near]
        i = int(np.argmin((line[:, 0] - self.x) ** 2 + (line[:, 1] - self.y) ** 2))
        x, y, psi = line[i]
        self.s = float(grid[i])
        offset = -math.sin(psi) * (self.x - x) + math.cos(psi) * (self.y - y)
        return offset, self.psi - psi

    def _gap(self, offset: float) -> float:
        gaps = [a.s - a.half_length_m - self.bumper_s for a in self.actors
                if abs(a.offset - offset) < a.half_width_m + self._cfg.ego_width_m / 2.0
                and a.s + a.half_length_m > self.bumper_s - 1.0]
        return min(gaps, default=math.inf)

    # --- synthetic perception ----------------------------------------------- #

    def _perceive(self) -> ScenePerception:
        self._frame += 1
        scene = ScenePerception(IMAGE_W, IMAGE_H, frame_index=self._frame, timestamp_s=self.t)
        scene.ego_lane = self._see_lane()
        n = self.noise
        for a in self.actors:
            seen = self._see(a.s - a.half_length_m, a.offset, a)
            if self._rng.random() < n.id_switch:
                a.track_id, self._next_id = self._next_id, self._next_id + 1
            if seen is not None and self.objects_visible(self.t):
                d, y, bbox = seen
                scene.tracks.append(Track(a.track_id, Detection(0, a.kind, 0.7, bbox), hits=5,
                                          distance_m=d, lateral_m=y))
        scene.free_space = self._see_free_space() if self.free_space_works else None
        if self._frame % self.signs_every == 0:
            self._last_look = self._look_for_signs()
        scene.signs, scene.traffic_lights = (list(found) for found in self._last_look)
        return scene

    def _see_free_space(self) -> FreeSpace:
        """Road ahead up to the nearest thing on it, as segmentation would say."""
        ahead = [a.s - a.half_length_m - self.camera_s for a in self.actors
                 if abs(a.offset) < 1.0 + a.half_width_m and a.s > self.camera_s]
        distance = min([59.5, *ahead])
        return FreeSpace([], 1.0, distance if distance >= 3.0 else None)

    def _look_for_signs(self) -> tuple[list[TrafficSign], list[TrafficLight]]:
        signs, lights = [], []
        for z in self.signs:
            seen = self._see(z.s, z.offset, z, self.sign_range_m)
            if seen is not None:
                signs.append(TrafficSign(z.kind, z.kind, float(self._rng.uniform(0.4, 0.95)),
                                         seen[2], z.speed_limit_kmh, seen[0], seen_at_s=self.t))
        for z in self.lights:
            seen = self._see(z.s, z.offset, z, self.sign_range_m)
            if seen is not None:
                lights.append(TrafficLight(z.state(self.t), float(self._rng.uniform(0.4, 0.95)),
                                           seen[2], seen[0], seen_at_s=self.t))
        return signs, lights

    def _see_lane(self) -> EgoLane | None:
        n, rng = self.noise, self._rng
        if not self.lane_visible(self.t) or rng.random() < n.lane_dropout:
            return None
        s = np.arange(self.camera_s, min(self.camera_s + 35.0, self.length), 0.5)
        x, y = self._to_vehicle(s, np.zeros_like(s))
        keep = (x > 3.0) & (x < 30.0)
        if keep.sum() < 6:
            return None
        c2, c1, c0 = np.polyfit(x[keep], y[keep], 2)
        # Perturb where the lane was *measured* (around 8 m), as a real fit would.
        d2 = rng.normal(0.0, n.lane_curvature / 2.0)
        d1 = rng.normal(0.0, n.lane_heading_rad) - 2.0 * d2 * 8.0
        d0 = rng.normal(0.0, n.lane_offset_m) - d1 * 8.0 - d2 * 64.0
        return EgoLane((float(c0 + d0), float(c1 + d1), float(c2 + d2)), LANE_WIDTH_M,
                       confidence=float(rng.uniform(0.6, 0.95)), x_max_m=float(x[keep].max()))

    def _see(self, s: float, offset: float, thing: Actor | Sign | Light, reach_m: float = 55.0
             ) -> tuple[float, float, tuple[int, int, int, int]] | None:
        """(distance, lateral, bbox) as perceived, or None if not detected."""
        n, rng = self.noise, self._rng
        x, y = (float(v[0]) for v in self._to_vehicle(np.array([s]), np.array([offset])))
        thing.bias = 0.97 * thing.bias + rng.normal(0.0, n.distance_bias) * math.sqrt(1 - 0.97 ** 2)
        if not 1.5 < x < reach_m or abs(y / x) > IMAGE_W / 2.0 / FOCAL:
            return None
        if rng.random() < n.object_dropout:
            return None
        bearing = y / x + rng.normal(0.0, n.bearing_rad)
        d = max(0.5, x * (1.0 + thing.bias + rng.normal(0.0, n.distance_ratio)))
        u, half = IMAGE_W / 2.0 - FOCAL * bearing, 0.4 * FOCAL / x
        return d, d * bearing, (int(u - half), 200, int(u + half), 260)


def drive(world: ToyWorld, seconds: float, config: ControlConfig | None = None) -> list[Record]:
    """Run the controller in ``world`` and return the log."""
    controller = DrivingController(config)
    for _ in range(round(seconds / world.dt)):
        if world.s > world.length - 45.0:
            break
        world.step(controller.step(*world.observe()))
    return world.log


def rms_offset(log: list[Record]) -> float:
    """Root-mean-square distance from the lane centre."""
    return math.sqrt(sum(r.offset ** 2 for r in log) / len(log))
