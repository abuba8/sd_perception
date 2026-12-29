"""The loop, the scorer, and above all: no ground truth for the driver."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, fields
from types import SimpleNamespace

import numpy as np
import pytest

from control.closed_loop import (OraclePerception, OracleSim, Sensors, VisionPerception,
                                 drive_episode)
from control.controller import DrivingController
from control.scoring import Scorer
from perception.types import ControlCommand, EgoLane, EgoState, ScenePerception
from scripts.evaluate_driving import merge, settings_of, to_markdown

GT = {"lateral_offset_m": 0.2, "heading_error_rad": 0.0, "curvature": 0.0, "lane_width_m": 3.5,
      "collision": False, "lead_distance_m": None, "next_stop_line_m": None,
      "next_stop_kind": None, "light_state": None, "speed_limit_kmh": 50,
      "route_progress_m": 0.0, "route_length_m": 100.0}


class Forbidden(dict):
    """Ground truth that must not be touched."""

    def __getitem__(self, key):
        raise AssertionError(f"ground truth {key!r} was read while driving")

    get = __iter__ = keys = items = values = __getitem__


@dataclass
class FakeObservation:
    frame_bgr: np.ndarray
    ego: EgoState
    gt: dict
    done: bool
    manual: bool = False
    episode: int = 1


@dataclass
class FakeSim:
    """Counts time and gains a little speed; the picture is black."""

    gt: dict
    length: int = 20
    restart_at: int = 10 ** 9                # someone presses R at this step
    objects: list[dict] = field(default_factory=list)
    commands: list[ControlCommand] = field(default_factory=list)

    def _observe(self) -> FakeObservation:
        n = len(self.commands)
        return FakeObservation(np.zeros((480, 640, 3), np.uint8),
                               EgoState(min(5.0, 0.5 * n), 0.1 * n), self.gt, n >= self.length,
                               episode=1 + (n >= self.restart_at))

    def reset(self, scenario=None, seed=None) -> FakeObservation:
        self.commands.clear()
        return self._observe()

    def step(self, command: ControlCommand) -> FakeObservation:
        self.commands.append(command)
        return self._observe()

    def truth(self) -> SimpleNamespace:
        return SimpleNamespace(objects=self.objects)


class FakeVision:
    """Always sees a lane 0.3 m to the left; notes when it was used."""

    def __init__(self) -> None:
        self.calls: list[float] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def __call__(self, sensors: Sensors) -> ScenePerception:
        self.calls.append(sensors.ego.timestamp_s)
        return ScenePerception(640, 480, ego_lane=EgoLane((0.3, 0.0, 0.0), 3.5, 0.9),
                               timestamp_s=sensors.ego.timestamp_s)


def test_vision_drive_never_reads_ground_truth():
    sim = FakeSim(gt=Forbidden())
    steps = list(drive_episode(sim, FakeVision(), DrivingController(), sim.reset()))
    assert len(steps) == 21                  # 20 decisions and the final frame
    assert sim.commands[-1].throttle > 0


def test_commands_do_not_depend_on_ground_truth():
    drives = []
    for gt in (GT, {**GT, "lateral_offset_m": -1.0, "light_state": "red", "next_stop_line_m": 5.0}):
        sim = FakeSim(gt=gt)
        list(drive_episode(sim, FakeVision(), DrivingController(), sim.reset()))
        drives.append(sim.commands)
    assert drives[0] == drives[1]


def test_sensors_have_no_room_for_ground_truth():
    assert {f.name for f in fields(Sensors)} == {"frame_bgr", "ego"}
    assert {f.name for f in fields(EgoState)} == {"speed_mps", "timestamp_s"}
    for part in (VisionPerception, drive_episode):
        source = inspect.getsource(part)
        assert ".gt" not in source and "truth(" not in source and "Oracle" not in source


def test_perception_can_run_less_often_than_control():
    vision, sim = FakeVision(), FakeSim(gt=GT)
    list(drive_episode(sim, vision, DrivingController(), sim.reset(), perception_every=4))
    assert len(vision.calls) == 5 and len(sim.commands) == 20


def test_a_restart_in_the_game_resets_perception_too():
    vision, sim = FakeVision(), FakeSim(gt=GT, restart_at=10)
    list(drive_episode(sim, vision, DrivingController(), sim.reset()))
    assert vision.resets == 2                # at the start and at the restart


def test_oracle_describes_the_lane_from_the_cars_point_of_view():
    sim = OracleSim(FakeSim(gt=GT, objects=[
        {"class": "car", "bbox": [300, 200, 340, 240], "distance_m": 20.0},
        {"class": "sign", "bbox": [500, 200, 520, 220], "distance_m": 18.0, "kind": "stop",
         "kmh": None},
        {"class": "traffic_light", "bbox": [500, 100, 510, 130], "distance_m": 30.0,
         "state": "red"},
        {"class": "car", "distance_m": 40.0}]))                # hidden: no visible box
    observation = sim.reset()
    scene = OraclePerception(sim)(Sensors(observation.frame_bgr, observation.ego))
    assert scene.ego_lane.coeffs[0] == pytest.approx(-0.2)     # we are left, the lane is right
    assert len(scene.tracks) == 1
    assert scene.tracks[0].lateral_m == pytest.approx(0.0)
    assert scene.signs[0].kind == "stop" and scene.traffic_lights[0].state == "red"


# --- scoring ------------------------------------------------------------------ #

def score(rows: list[tuple[dict, float]]):
    scorer = Scorer("town", 0, "vision")
    for i, (gt, speed) in enumerate(rows):
        scorer.add({**GT, **gt}, speed, 0.1 * i, "cruise", True, 0.0)
    return scorer.result("finished")


def approach(kind: str, speed_at_line: float, light: str | None = None):
    """Drive over a line; the car's speed is ``speed_at_line`` just before it."""
    rows = [({"next_stop_line_m": d, "next_stop_kind": kind, "light_state": light,
              "route_progress_m": 50.0 - d}, 5.0 if d > 4 else speed_at_line)
            for d in np.arange(20.0, 0.0, -0.5)]
    return rows + [({"route_progress_m": 51.0}, 5.0)]


def test_scorer_judges_stop_signs():
    assert score(approach("stop_sign", 0.0)).stop_sign_violations == 0
    ran = score(approach("stop_sign", 5.0))
    assert (ran.stop_signs, ran.stop_sign_violations) == (1, 1)


@pytest.mark.parametrize("colour, violations", [("red", 1), ("yellow", 0), ("green", 0)])
def test_scorer_judges_lights(colour, violations):
    result = score(approach("light", 5.0, colour))
    assert (result.lights, result.red_light_violations) == (1, violations)


def test_scorer_measures_lane_keeping_and_speeding():
    result = score([({"lateral_offset_m": 1.0, "route_progress_m": i * 5.0}, 15.0)
                    for i in range(21)])
    assert result.lateral_rms_m == pytest.approx(1.0)
    assert result.out_of_lane_s == pytest.approx(2.0)       # 1.0 + 0.9 > 1.75
    assert result.max_over_limit_kmh == pytest.approx(4.0)
    assert result.speeding_s == pytest.approx(2.0)
    assert result.completion == pytest.approx(1.0)


# --- evaluation script --------------------------------------------------------- #

def test_report_keeps_experiments_apart_and_replaces_repeated_runs():
    base = score([({"route_progress_m": i * 5.0}, 5.0) for i in range(21)]).as_dict()
    old = {**base, "weights": "aaa", "code": "c1", "seed": 11}
    other_code = {**old, "code": "c2"}
    other_weights = {**old, "weights": "bbb"}
    no_signs = {**old, "signs": False}
    repeated = {**old, "ended_by": "collision"}
    results = merge([old, other_weights, no_signs, other_code], [repeated])
    assert len(results) == 4
    assert sum(r["ended_by"] == "collision" for r in results) == 1
    text = to_markdown(results)
    assert "`c2`" in text and "`aaa`" in text and "`bbb`" in text and "sign reading **off**" in text


def test_oracle_runs_do_not_depend_on_weights():
    run = {**score([({}, 5.0)] * 5).as_dict(), "perception": "oracle"}
    assert settings_of({**run, "weights": "aaa"}) == settings_of({**run, "weights": "bbb"})
