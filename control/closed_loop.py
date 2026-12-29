"""The closed loop: game -> perception -> controller -> game.

This file is also where the project's honesty rule is enforced. The game sends
ground truth along with every frame, for scoring. ``drive_episode`` strips it:
perception and controller are handed ``Sensors``, a type that has no place for
it. The scorer sits outside the loop and receives everything, but returns
nothing.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from control.controller import DrivingController
from perception.types import (CLASS_TRAFFIC_LIGHT, ControlCommand, Detection, EgoLane, EgoState,
                              ScenePerception, Track, TrafficLight, TrafficSign)

if TYPE_CHECKING:
    from perception.geometry import CameraModel
    from sim.bridge import Observation, Truth

SIM_CAMERA = Path(__file__).resolve().parent.parent / "configs" / "cameras" / "sim.yaml"


class Sim(Protocol):
    """The part of ``sim.bridge.SimBridge`` that the loop needs."""

    def reset(self, scenario: str | None = None, seed: int | None = None) -> Observation: ...
    def step(self, command: ControlCommand) -> Observation: ...
    def truth(self) -> Truth: ...


@dataclass(frozen=True)
class Sensors:
    """Everything the car may know: a camera picture and a speedometer."""

    frame_bgr: np.ndarray
    ego: EgoState


class Perceive(Protocol):
    """Pictures in, scenes out; ``reset`` forgets the previous episode."""

    def reset(self) -> None: ...
    def __call__(self, sensors: Sensors) -> ScenePerception: ...


@dataclass(frozen=True)
class Step:
    """One turn of the loop, for scoring, logging and display."""

    observation: Observation
    scene: ScenePerception
    command: ControlCommand
    perception_s: float


def drive_episode(sim: Sim, perceive: Perceive, controller: DrivingController,
                  first: Observation, realtime: bool = False,
                  perception_every: int = 1) -> Iterator[Step]:
    """Drive from ``first`` until the game says done, yielding every step.

    ``perception_every`` = n looks at every n-th frame only; the controller
    fills the gaps by dead reckoning, as it does when networks are slow.
    """
    observation = first
    controller.reset()
    perceive.reset()
    scene: ScenePerception | None = None
    count = 0
    while not observation.done:
        sensors = Sensors(observation.frame_bgr, observation.ego)
        started = time.perf_counter()
        if scene is None or count % perception_every == 0:
            scene = perceive(sensors)
        elapsed = time.perf_counter() - started
        ego = sensors.ego
        if realtime:
            # The world did not wait while the networks were thinking. Telling
            # the controller the true time lets it undo that delay.
            ego = EgoState(ego.speed_mps, ego.timestamp_s + elapsed)
        command = controller.step(scene, ego)
        yield Step(observation, scene, command, elapsed)
        episode, manual = observation.episode, observation.manual
        observation = sim.step(command)
        if observation.episode != episode:       # someone pressed R in the game
            controller.reset()
            perceive.reset()                     # its tracks belong to the old road
            scene = None
        elif manual and not observation.manual:
            controller.take_over()
        count += 1
    if scene is not None:
        # The last frame needs no driving, but it tells how the episode ended.
        yield Step(observation, scene, command, 0.0)


class VisionPerception:
    """The real thing: neural networks on the camera picture."""

    def __init__(self, device: str = "auto", signs: bool = True, signs_every: int = 2) -> None:
        """``signs=False`` skips sign reading: no stop signs, no speed limits."""
        from perception.config import PerceptionConfig
        from perception.geometry import CameraModel
        from perception.pipeline import PerceptionPipeline

        self._pipeline = PerceptionPipeline(
            PerceptionConfig(device=device, enable_signs=signs, signs_every=signs_every),
            CameraModel.from_yaml(SIM_CAMERA))

    @property
    def camera(self) -> CameraModel:
        """Camera geometry, for projecting the lane when drawing."""
        return self._pipeline.current_camera

    def reset(self) -> None:
        """Forget tracks and lanes of the previous episode."""
        self._pipeline.reset()

    def __call__(self, sensors: Sensors) -> ScenePerception:
        return self._pipeline.process(sensors.frame_bgr, sensors.ego.timestamp_s)


@dataclass
class OracleSim:
    """A game that lets ``OraclePerception`` peek at the answers.

    DEBUGGING TOOL. If the car drives badly with perfect perception, the fault
    is in control; if only with vision, it is in perception. Results obtained
    this way say nothing about self-driving and must be labelled "oracle".
    """

    sim: Sim
    latest: Observation | None = field(default=None, init=False)

    def reset(self, scenario: str | None = None, seed: int | None = None) -> Observation:
        self.latest = self.sim.reset(scenario, seed)
        return self.latest

    def step(self, command: ControlCommand) -> Observation:
        self.latest = self.sim.step(command)
        return self.latest

    def truth(self) -> Truth:
        return self.sim.truth()


class OraclePerception:
    """Builds a perfect ``ScenePerception`` from ground truth. See ``OracleSim``."""

    MAX_RANGE_M = 60.0

    def __init__(self, sim: OracleSim) -> None:
        self._sim = sim
        self._frame = 0
        self._next_id = 0

    def reset(self) -> None:
        """Nothing to forget: every answer comes fresh from the game."""

    def __call__(self, sensors: Sensors) -> ScenePerception:
        assert self._sim.latest is not None
        gt = self._sim.latest.gt
        height, width = sensors.frame_bgr.shape[:2]
        self._frame += 1
        scene = ScenePerception(width, height, frame_index=self._frame,
                                timestamp_s=sensors.ego.timestamp_s)
        # The lane as seen from the car is the mirror image of the car as seen
        # from the lane. Only the curvature right here is known, not further on.
        scene.ego_lane = EgoLane(
            coeffs=(-gt["lateral_offset_m"], -math.tan(gt["heading_error_rad"]),
                    gt["curvature"] / 2.0),
            width_m=gt["lane_width_m"], confidence=1.0)
        focal = 502.3 / 640.0 * width
        for thing in self._sim.truth().objects:
            if "bbox" not in thing:              # completely hidden
                continue
            bbox = tuple(int(v) for v in thing["bbox"])
            distance = float(thing["distance_m"])
            if distance > self.MAX_RANGE_M:
                continue
            kind = thing["class"]
            if kind == "sign":
                scene.signs.append(self._sign(thing, bbox, distance))
            elif kind == CLASS_TRAFFIC_LIGHT:
                scene.traffic_lights.append(TrafficLight(thing["state"], 1.0, bbox, distance))
            else:
                lateral = distance * (width / 2.0 - (bbox[0] + bbox[2]) / 2.0) / focal
                # The game does not number its objects. A fresh id every time
                # makes the controller associate them by position.
                self._next_id += 1
                scene.tracks.append(Track(self._next_id, Detection(0, kind, 1.0, bbox), hits=9,
                                          distance_m=distance, lateral_m=lateral))
        scene.detections = [t.detection for t in scene.tracks]
        return scene

    @staticmethod
    def _sign(thing: dict, bbox: tuple[int, int, int, int], distance: float) -> TrafficSign:
        kind = thing.get("kind", "other")
        return TrafficSign(kind, kind, 1.0, bbox, thing.get("kmh"), distance)
