"""Whole pipeline with fake networks, plus free space and drawing."""

from dataclasses import replace

import numpy as np
import pytest

from perception.config import PerceptionConfig
from perception.free_space import estimate_free_space, remove_bonnet
from perception.geometry import CameraModel
from perception.pipeline import PerceptionPipeline
from perception.types import (
    SEG_EGO,
    SEG_MOVABLE,
    SEG_ROAD,
    SEG_UNDRIVABLE,
    ControlCommand,
    Detection,
    EgoLane,
    SegmentationResult,
    TrafficSign,
)
from perception.utils import choose_cpu_threads
from perception.visualize import draw_scene
from tests.lane_scenes import render

CAMERA = CameraModel(width=640, height=480, fx=502.3, fy=502.3, cx=320.0, cy=240.0,
                     height_m=1.22)
FRAME = np.full((480, 640, 3), 90, np.uint8)


class Fake:
    """Stands in for any network: returns a canned answer and counts calls."""

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def detect(self, frame_bgr):
        self.calls += 1
        return self.answer(self.calls) if callable(self.answer) else self.answer

    predict = detect


def car_at(distance, name="car", class_id=0, y=0.0):
    u, v = CAMERA.ground_to_pixel(np.array([[distance, y]]))[0]
    half, tall = 0.9 * CAMERA.fx / distance, 1.5 * CAMERA.fy / distance
    return Detection(class_id, name, 0.9,
                     tuple(int(round(n)) for n in (u - half, v - tall, u + half, v)))


def make(detections=(), signs=(), light="red", camera=CAMERA, **options):
    fakes = {"detector": Fake(detections), "segmenter": Fake(render(CAMERA, 0.3)),
             "sign_reader": Fake(signs)}
    pipeline = PerceptionPipeline(PerceptionConfig(device="cpu", **options), camera, **fakes,
                                  light_classifier=lambda frame, bbox: (light, 0.9))
    return pipeline, fakes


def run(pipeline, frames, dt=0.1):
    for i in range(frames):
        scene = pipeline.process(FRAME, i * dt)
    return scene


def test_full_scene():
    lamp = Detection(4, "traffic_light", 0.8, (400, 100, 410, 130))
    stop = TrafficSign("stop", "Stop", 0.9, (500, 150, 530, 180))
    pipeline, _ = make([car_at(20.0, y=1.0), lamp], [stop])
    scene = run(pipeline, 4)
    (track,) = scene.tracks                                  # the lamp is not a road user
    assert track.distance_m == pytest.approx(20.0, rel=0.06)
    assert track.lateral_m == pytest.approx(1.0, abs=0.1)
    assert scene.ego_lane.y_at(8.0) == pytest.approx(0.3, abs=0.1)
    (seen_light,) = scene.traffic_lights
    assert seen_light.state == "red"
    assert seen_light.distance_m == pytest.approx(502.3 * 0.95 / 30, rel=0.02)
    assert scene.signs[0].kind == "stop"
    assert scene.signs[0].distance_m == pytest.approx(502.3 * 0.75 / 30, rel=0.02)
    assert scene.free_space.distance_ahead_m > 30
    assert scene.frame_index == 3 and scene.timings.total_ms > 0


def test_camera_file_can_override_known_sizes():
    lamp = Detection(4, "traffic_light", 0.8, (400, 100, 410, 130))
    pipeline, _ = make([lamp], camera=replace(CAMERA, object_heights={"traffic_light": 1.4}))
    (light,) = run(pipeline, 3).traffic_lights
    assert light.distance_m == pytest.approx(502.3 * 1.4 / 30, rel=0.02)
    with pytest.raises(ValueError, match="trafic_light"):
        make(camera=replace(CAMERA, object_heights={"trafic_light": 1.4}))


def test_closing_speed_through_the_whole_pipeline():
    pipeline, _ = make(lambda call: [car_at(40.0 - 0.5 * call)])   # 5 m/s at 10 Hz
    scene = run(pipeline, 30)
    assert scene.tracks[0].rel_speed_mps == pytest.approx(-5.0, abs=1.0)


def test_slow_stages_run_every_nth_frame():
    pipeline, fakes = make(lambda call: [car_at(20.0)], detect_every=3, segment_every=2,
                           signs_every=4)
    scene = run(pipeline, 12)
    assert (fakes["detector"].calls, fakes["segmenter"].calls,
            fakes["sign_reader"].calls) == (4, 6, 3)
    assert len(scene.tracks) == 1                            # carried across
    assert scene.ego_lane.source == "memory"                 # frame 11 was not segmented


@pytest.mark.parametrize("stage", ["detection", "segmentation", "signs"])
def test_disabled_stage_never_runs_its_network(stage):
    pipeline, fakes = make([car_at(20.0)], **{f"enable_{stage}": False})
    scene = run(pipeline, 3)
    name = {"detection": "detector", "segmentation": "segmenter", "signs": "sign_reader"}[stage]
    assert fakes[name].calls == 0
    if stage == "detection":
        assert scene.tracks == [] and scene.ego_lane is not None
    if stage == "segmentation":
        assert scene.ego_lane is None and scene.free_space is None and scene.tracks


def test_signs_and_lights_say_when_they_were_really_seen():
    lamp = Detection(4, "traffic_light", 0.8, (400, 100, 410, 130))
    stop = TrafficSign("stop", "Stop", 0.9, (500, 150, 530, 180))
    # The sign is read on frames 0, 2, 4; the light vanishes after frame 3.
    pipeline, _ = make(lambda call: [lamp] if call <= 4 else [], [stop], signs_every=2)
    scenes = [pipeline.process(FRAME, i * 0.1) for i in range(6)]
    assert [s.signs[0].seen_at_s for s in scenes[2:]] == pytest.approx([0.2, 0.2, 0.4, 0.4])
    assert [s.traffic_lights[0].seen_at_s for s in scenes[2:]] == pytest.approx(
        [0.2, 0.3, 0.3, 0.3])


def test_sign_distance_uses_the_voted_kind_on_the_latest_box():
    looks = {1: ("stop", "Stop", 30), 2: ("stop", "Stop", 30), 3: ("other", "Unknown sign", 40)}

    def read(call):
        kind, label, size = looks[call]
        return [TrafficSign(kind, label, 0.9, (500, 150, 500 + size, 150 + size))]

    pipeline, _ = make(signs=read, signs_every=1)
    (seen,) = run(pipeline, 3).signs
    assert seen.kind == "stop"
    assert seen.distance_m == pytest.approx(502.3 * 0.75 / 40, rel=0.02)


def test_time_running_backwards_resets_the_pipeline():
    stop = TrafficSign("stop", "Stop", 0.9, (500, 150, 530, 180))
    pipeline, fakes = make([car_at(20.0)], [stop])
    for i in range(6):
        pipeline.process(FRAME, 100.0 + i * 0.1)
    fakes["segmenter"].answer = SegmentationResult(
        np.full((480, 640), SEG_UNDRIVABLE, np.uint8), np.zeros((480, 640), np.float32))
    scene = pipeline.process(FRAME, 0.0)
    assert (scene.ego_lane, scene.tracks, scene.signs, scene.frame_index) == (None, [], [], 0)


def test_reset_forgets_everything():
    pipeline, _ = make([car_at(20.0)])
    run(pipeline, 5)
    pipeline.reset()
    scene = pipeline.process(FRAME, 0.0)
    assert scene.tracks == [] and scene.frame_index == 0


def test_wrong_frame_size_is_an_error():
    pipeline, _ = make()
    with pytest.raises(ValueError, match="camera"):
        pipeline.process(np.zeros((720, 1280, 3), np.uint8), 0.0)


# -- free space -------------------------------------------------------------- #
def road_mask():
    mask = np.full((480, 640), SEG_UNDRIVABLE, np.uint8)
    mask[241:, 100:540] = SEG_ROAD
    return mask


def test_free_space_stops_at_the_first_obstacle():
    mask = road_mask()
    mask[300:340, 300:340] = SEG_MOVABLE
    mask[470:] = SEG_EGO                                     # our own bonnet is no obstacle
    free = estimate_free_space(mask, CAMERA)
    assert len(free.profile) == 640
    assert free.profile[200] == 241
    assert free.profile[320] == 340                          # road behind it does not count
    assert free.profile[50] == 480
    assert free.coverage == pytest.approx(440 / 640)


def test_distance_ahead_ends_at_an_obstacle_on_our_path():
    mask = road_mask()
    row = int(CAMERA.ground_to_pixel(np.array([[15.0, 0.0]]))[0, 1])
    mask[200:row, 250:390] = SEG_MOVABLE
    assert estimate_free_space(mask, CAMERA).distance_ahead_m == pytest.approx(15.0, abs=1.0)
    # The same obstacle is irrelevant to a lane that bends away from it.
    bend = EgoLane((0.0, 0.0, 0.02), 3.6, 1.0)
    assert estimate_free_space(mask, CAMERA, bend).distance_ahead_m > 16.0


def test_invisible_bonnet_becomes_what_lies_above_it():
    mask = road_mask()
    mask[400:, 300:340] = SEG_MOVABLE
    mask[440:] = SEG_EGO
    filled = remove_bonnet(mask)
    assert filled[479, 200] == SEG_ROAD
    assert filled[479, 50] == SEG_UNDRIVABLE
    assert filled[479, 320] == SEG_MOVABLE                   # not painted over as road
    np.testing.assert_array_equal(filled[:440], mask[:440])


@pytest.mark.parametrize("visible, expected", [(True, SEG_EGO), (False, SEG_ROAD)])
def test_bonnet_setting_of_the_camera_is_respected(visible, expected):
    pipeline, fakes = make(camera=replace(CAMERA, bonnet_visible=visible))
    scene = render(CAMERA, 0.0)
    scene.class_map[460:] = SEG_EGO
    fakes["segmenter"].answer = scene
    result = run(pipeline, 1)
    assert result.segmentation.class_map[475, 320] == expected
    assert result.free_space.profile[320] < 300


# -- drawing ----------------------------------------------------------------- #
def test_drawing_leaves_the_input_alone_and_handles_an_empty_scene():
    pipeline, _ = make([car_at(20.0)], [TrafficSign("stop", "Stop", 0.9, (600, 0, 639, 30))])
    scene = run(pipeline, 4)
    before = FRAME.copy()
    command = ControlCommand(steer=0.4, throttle=0.3, reason="a reason " * 20)
    drawn = draw_scene(FRAME, scene, command, camera=CAMERA, speed_mps=8.0)
    np.testing.assert_array_equal(FRAME, before)
    assert drawn.shape == FRAME.shape and (drawn != FRAME).mean() > 0.05

    empty, _ = make(enable_detection=False, enable_segmentation=False, enable_signs=False)
    draw_scene(FRAME, empty.process(FRAME, 0.0))


# -- threads ----------------------------------------------------------------- #
def test_thread_choice(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    monkeypatch.setattr("os.getloadavg", lambda: (0.1, 0, 0), raising=False)
    assert choose_cpu_threads() == 4
    monkeypatch.setattr("os.getloadavg", lambda: (9.0, 0, 0), raising=False)
    assert choose_cpu_threads() == 1
    assert choose_cpu_threads(3) == 3
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert choose_cpu_threads() == 2
