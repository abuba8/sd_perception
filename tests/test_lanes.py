"""Lane estimation against synthetic scenes with known geometry."""

import cv2
import numpy as np
import pytest

from perception.geometry import CameraModel
from perception.lane_fit import LaneConfig, extract_lane_points, parallel_curve
from perception.lanes import ClassicalLaneDetector, LearnedLaneEstimator
from perception.types import SEG_UNDRIVABLE, SegmentationResult
from tests.lane_scenes import centre_error, render

CAMERA = CameraModel(width=640, height=480, fx=502.3, fy=502.3, cx=320.0, cy=240.0,
                     height_m=1.22)


def estimate(scene, camera=CAMERA):
    return LearnedLaneEstimator(camera).estimate(scene, 0.0)


def empty_scene():
    shape = (CAMERA.height, CAMERA.width)
    return SegmentationResult(np.full(shape, SEG_UNDRIVABLE, np.uint8),
                              np.zeros(shape, np.float32))


@pytest.mark.parametrize("offset", [-0.9, 0.0, 0.9])
@pytest.mark.parametrize("heading", [-0.08, 0.0, 0.08])
@pytest.mark.parametrize("curvature", [-0.02, 0.0, 0.02])
def test_accuracy_over_offsets_headings_and_curves(offset, heading, curvature):
    lanes, ego = estimate(render(CAMERA, offset, heading, curvature))
    assert ego.source == "lanes"
    assert {lane.side for lane in lanes} == {"left", "right"}
    assert ego.width_m == pytest.approx(3.6, abs=0.1)
    seen = np.arange(5.0, min(25.0, ego.x_max_m), 1.0)
    assert centre_error(ego, offset, heading, curvature, seen).max() < 0.15


def test_tight_bend_is_good_near_the_car():
    _, ego = estimate(render(CAMERA, 0.2, 0.0, 1 / 20.0))
    # A parabola cannot follow a 20 m arc exactly; it must be good where we steer.
    assert centre_error(ego, 0.2, 0.0, 1 / 20.0, np.arange(4.0, 13.0)).max() < 0.2


@pytest.mark.parametrize("extras", [
    {"left": "dashed"},                          # nothing but dashes
    {"noise": 1.0},                              # blobs, holes, grain
    {"stop_line_at": 9.0},
    {"zebra_at": 8.0},
    {"extra_offsets": (5.4, -5.4)},              # neighbouring lanes
])
def test_clutter_does_not_move_the_lane(extras):
    _, ego = estimate(render(CAMERA, 0.3, 0.03, 0.005, dash_phase=5.0, **extras))
    assert centre_error(ego, 0.3, 0.03, 0.005, np.arange(5.0, 20.0)).max() < 0.2


@pytest.mark.parametrize("missing", ["left", "right"])
def test_one_line_is_offset_by_half_the_known_width(missing):
    kwargs = {"left": "solid", "right": "solid", missing: "none"}
    lanes, ego = estimate(render(CAMERA, -0.4, 0.02, 0.01, **kwargs))
    assert ego.source == "single_lane"
    assert len(lanes) == 1 and lanes[0].side != missing
    assert centre_error(ego, -0.4, 0.02, 0.01).max() < 0.15
    _, both = estimate(render(CAMERA, -0.4, 0.02, 0.01, right="solid"))
    assert ego.confidence < both.confidence


def test_road_edges_when_there_is_no_paint():
    _, ego = estimate(render(CAMERA, 0.0, 0.0, 0.0, left="none", right="none"))
    assert ego.source == "road"
    assert ego.confidence <= 0.4
    assert centre_error(ego, 0.0, 0.0, 0.0).max() < 0.5


def test_nothing_visible_means_no_lane():
    assert estimate(empty_scene()) == ([], None)


def test_memory_is_labelled_fades_and_ends():
    estimator = LearnedLaneEstimator(CAMERA)
    _, seen = estimator.estimate(render(CAMERA, 0.2), 0.0)
    confidences = [seen.confidence]
    for t in (0.1, 0.4, 0.8):
        lanes, ego = estimator.estimate(empty_scene(), t)
        assert lanes == [] and ego.source == "memory"
        confidences.append(ego.confidence)
    assert confidences == sorted(confidences, reverse=True)
    assert estimator.estimate(empty_scene(), 2.0) == ([], None)


def test_memory_confidence_never_grows_when_the_clock_jumps_back():
    estimator = LearnedLaneEstimator(CAMERA)
    _, seen = estimator.estimate(render(CAMERA, 0.2), 60.0)
    assert estimator.recall(0.0).confidence <= seen.confidence


def test_single_wild_frame_is_rejected_but_a_lasting_change_is_accepted():
    estimator = LearnedLaneEstimator(CAMERA)
    for i in range(5):
        estimator.estimate(render(CAMERA, 0.0), i * 0.1)
    jumped = render(CAMERA, 1.4)
    _, ego = estimator.estimate(jumped, 0.5)
    assert ego.source == "memory" and abs(ego.coeffs[0]) < 0.1
    for i in range(3):
        _, ego = estimator.estimate(jumped, 0.6 + i * 0.1)
    assert ego.coeffs[0] == pytest.approx(1.4, abs=0.15)


def test_changing_lane_switches_to_the_new_lane():
    """Drift 3.6 m to the left: the offset must wrap from -1.8 to +1.8."""
    estimator = LearnedLaneEstimator(CAMERA)
    centres = []
    for i, drift in enumerate(np.linspace(0.0, 3.6, 37)):
        scene = render(CAMERA, -drift, left="dashed", right="solid", extra_offsets=(5.4,))
        _, ego = estimator.estimate(scene, i * 0.1)
        centres.append(ego.coeffs[0])
    assert abs(centres[0]) < 0.1 and abs(centres[-1]) < 0.2
    assert min(centres) < -1.5


def test_smoothing_reduces_jitter():
    rng = np.random.default_rng(0)
    estimator = LearnedLaneEstimator(CAMERA)
    raw, smooth = [], []
    for i in range(30):
        scene = render(CAMERA, rng.normal(0, 0.1))
        raw.append(estimate(scene)[1].coeffs[0])
        smooth.append(estimator.estimate(scene, i * 0.04)[1].coeffs[0])
    assert np.std(np.diff(smooth)) < 0.6 * np.std(np.diff(raw))


@pytest.mark.parametrize("pitch_deg", [-3.5, -0.5, 2.0, 3.6])
def test_auto_pitch_finds_the_mounting_angle(pitch_deg):
    true_camera = CAMERA.with_pitch(np.deg2rad(pitch_deg))
    estimator = LearnedLaneEstimator(CAMERA, auto_pitch=True)
    for i in range(80):
        scene = render(true_camera, 0.1, right="solid", dash_phase=i % 12)
        _, ego = estimator.estimate(scene, i * 0.1)
    assert np.rad2deg(estimator.camera.pitch_rad) == pytest.approx(pitch_deg, abs=0.25)
    assert ego.width_m == pytest.approx(3.6, abs=0.15)


def test_stop_line_pixels_are_not_lane_points():
    config = LaneConfig()
    scene = render(CAMERA, left="none", right="none", stop_line_at=10.0)
    assert len(extract_lane_points(scene.lane_prob, CAMERA, config)) == 0


def test_parallel_curve_of_a_circle():
    # Arc of radius 50 through the origin; 2 m to the left is radius 48.
    c0, c1, c2 = parallel_curve((0.0, 0.0, 1 / 100.0), 2.0, 0.0, 10.0)
    assert c0 == pytest.approx(2.0, abs=0.01)
    assert c2 == pytest.approx(1 / 96.0, rel=0.05)


def _photo(offset, curvature=0.0):
    """Grey road with painted lines, as the classical detector expects."""
    scene = render(CAMERA, offset, 0.0, curvature, right="solid")
    frame = np.full((CAMERA.height, CAMERA.width, 3), 90, np.uint8)
    frame[scene.lane_prob > 0.5] = 230
    return cv2.GaussianBlur(frame, (3, 3), 0)


@pytest.mark.parametrize("offset", [-0.5, 0.0, 0.5])
def test_classical_baseline_on_a_straight_road(offset):
    lanes, ego = ClassicalLaneDetector(CAMERA).estimate(_photo(offset))
    assert [lane.side for lane in lanes] == ["left", "right"]
    assert centre_error(ego, offset, 0.0, 0.0, np.arange(5.0, 15.0)).max() < 0.2


def test_classical_baseline_without_lines():
    blank = np.full((CAMERA.height, CAMERA.width, 3), 90, np.uint8)
    assert ClassicalLaneDetector(CAMERA).estimate(blank) == ([], None)


def test_nodding_camera_barely_moves_the_centreline():
    """Braking pitches the car by a fraction of a degree, unknown to us."""
    nodding = CAMERA.with_pitch(np.deg2rad(0.5))
    _, ego = estimate(render(nodding, 0.3, 0.02, 0.0), CAMERA)
    assert centre_error(ego, 0.3, 0.02, 0.0, np.arange(5.0, 15.0)).max() < 0.15
