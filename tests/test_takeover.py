"""Handing the wheel from a human to the autopilot."""

from __future__ import annotations

import numpy as np
import pytest

from control.controller import DrivingController
from control.closed_loop import SIM_CAMERA
from perception.free_space import estimate_free_space
from perception.geometry import CameraModel
from perception.types import (CLASS_CAR, SEG_LANE, SEG_ROAD, SEG_UNDRIVABLE, Detection, EgoLane,
                              EgoState, ScenePerception, Track, TrafficSign)

CAMERA = CameraModel.from_yaml(SIM_CAMERA)
LANE = 3.5


def view(offset_m: float, slab=(-2.2, 5.7), lines=(-1.75, 1.75, 5.25)) -> np.ndarray:
    """Class map of a straight road from a car ``offset_m`` left of its proper place."""
    rows, columns = np.mgrid[0:CAMERA.height, 0:CAMERA.width]
    mask = np.full(rows.shape, SEG_UNDRIVABLE, np.uint8)
    below = rows > CAMERA.cy + 5
    x = CAMERA.fy * CAMERA.height_m / np.maximum(rows - CAMERA.cy, 1)
    y = (CAMERA.cx - columns) * x / CAMERA.fx + offset_m
    mask[below & (y > slab[0]) & (y < slab[1])] = SEG_ROAD
    for line in lines:
        mask[below & (np.abs(y - line) < 0.1)] = SEG_LANE
    return mask


def scene(offset_m: float, t: float, lane: EgoLane, signs=(), tracks=(), **road) -> ScenePerception:
    return ScenePerception(CAMERA.width, CAMERA.height, ego_lane=lane, signs=list(signs),
                           tracks=list(tracks), timestamp_s=t,
                           free_space=estimate_free_space(view(offset_m, **road), CAMERA, lane))


def advice(offset_m: float, centre_m: float, source: str = "lanes", width: float = LANE,
           **road) -> str:
    """What a human in this place is told after the autopilot has watched for 2 s."""
    controller = DrivingController()
    lane = EgoLane((centre_m - offset_m, 0.0, 0.0), width, 0.9, source=source)
    for i in range(20):
        command = controller.step(scene(offset_m, i / 10, lane, **road), EgoState(0.0, i / 10))
    return command.wait


@pytest.mark.parametrize("offset", [-0.6, 0.0, 0.6])
def test_takes_over_in_the_proper_lane(offset):
    assert advice(offset, 0.0) == ""


def test_needs_a_moment_to_look_first():
    controller = DrivingController()
    command = controller.step(scene(0.0, 0.0, EgoLane((0, 0, 0), LANE, 0.9)), EgoState(0.0, 0.0))
    assert command.wait


@pytest.mark.parametrize("offset, imagined_lane", [(-4.6, -3.55), (8.0, 7.05)])
def test_does_not_take_over_on_the_pavement(offset, imagined_lane):
    # Seen from there, the edge of the road looks like the edge of a lane.
    assert "road" in advice(offset, imagined_lane, source="single_lane")


def test_does_not_take_over_on_the_wrong_side():
    assert "right" in advice(3.5, 3.5)


def test_other_lanes_of_a_motorway_are_fine():
    motorway = {"slab": (-4.6, 10.6), "lines": (-1.85, 1.85, 5.55, 9.25), "width": 3.7}
    assert [advice(d, d, **motorway) for d in (0.0, 3.7, 7.4)] == ["", "", ""]


def test_remembers_the_speed_limit_but_not_the_cars():
    controller = DrivingController()
    lane = EgoLane((0.0, 0.0, 0.0), LANE, 0.9)
    speed, limit = 8.0, 30
    for i in range(40):                                  # the human passes a sign
        t, ahead = i / 10, 20.0 - i / 10 * speed
        signs = [TrafficSign("speed_limit", "30", 0.95, (420, 200, 450, 230), limit, ahead, t)]
        controller.step(scene(0.0, t, lane, signs if ahead > 4 else ()), EgoState(speed, t))
    car = Track(1, Detection(0, CLASS_CAR, 0.9, (290, 250, 350, 310)), hits=9, distance_m=9.0, lateral_m=0.0)
    for i in range(40, 45):
        command = controller.step(scene(0.0, i / 10, lane, tracks=[car]), EgoState(speed, i / 10))
    assert command.mode != "cruise"
    controller.take_over()
    command = controller.step(scene(0.0, 4.5, lane), EgoState(speed, 4.5))
    assert controller.speed_limit_kmh == limit
    assert command.mode == "cruise"
