"""Camera geometry: hand-computed cases and round trips."""

from pathlib import Path

import numpy as np
import pytest

from perception.geometry import (
    BirdsEyeView,
    CameraModel,
    pitch_from_vanishing_row,
    vanishing_point,
)

SIM = CameraModel(width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0,
                  height_m=1.2, pitch_rad=0.0)
CAMERAS = Path(__file__).resolve().parent.parent / "configs" / "cameras"


def test_hand_computed_level_camera():
    # 60 px below the horizon: x = f h / 60 = 10 m. 50 px right at 10 m = 1 m right.
    x, y = SIM.pixel_to_ground(np.array([[370, 300]]))[0]
    assert x == pytest.approx(10.0)
    assert y == pytest.approx(-1.0)


def test_hand_computed_pitched_camera():
    # Looking 45 deg down, the optical axis hits the ground at x = h.
    camera = SIM.with_pitch(np.pi / 4)
    x, y = camera.pixel_to_ground(np.array([[320, 240]]))[0]
    assert (x, y) == (pytest.approx(1.2), pytest.approx(0.0))


def test_positive_pitch_raises_the_horizon():
    assert SIM.horizon_row == pytest.approx(240.0)
    assert SIM.with_pitch(0.05).horizon_row < 240.0


@pytest.mark.parametrize("pitch", [-0.05, 0.0, 0.03, 0.2])
def test_round_trip(pitch):
    camera = SIM.with_pitch(pitch)
    xy = np.random.default_rng(0).uniform([3, -8], [60, 8], size=(200, 2))
    np.testing.assert_allclose(camera.pixel_to_ground(camera.ground_to_pixel(xy)), xy,
                               atol=1e-6)


def test_no_ground_above_horizon_and_no_pixel_behind_camera():
    assert np.isnan(SIM.pixel_to_ground(np.array([[320, 240], [320, 100]]))).all()
    assert np.isnan(SIM.ground_to_pixel(np.array([[-5.0, 0.0]]))).all()


def test_scaled_camera_sees_the_same_ground():
    half = SIM.scaled(320, 240)
    full_px = np.array([[400.0, 350.0]])
    np.testing.assert_allclose(half.pixel_to_ground(full_px / 2), SIM.pixel_to_ground(full_px))


def _box(camera, x, y, height, width=1.8):
    """Image box of an upright board standing on the road."""
    feet = camera.ground_to_pixel(np.array([[x, y + width / 2], [x, y - width / 2]]))
    head = camera.ground_to_pixel(np.array([[x, y]]), z=height)
    return (int(round(feet[0, 0])), int(round(head[0, 1])),
            int(round(feet[1, 0])), int(round(feet[0, 1])))


@pytest.mark.parametrize("pitch", [0.0, 0.04])
def test_object_distance_on_ground(pitch):
    camera = SIM.with_pitch(pitch)
    x, y = camera.object_distance(_box(camera, 20.0, 2.0, 1.5), 1.5)
    assert x == pytest.approx(20.0, rel=0.03)
    assert y == pytest.approx(2.0, abs=0.15)


def test_object_near_horizon_uses_known_height():
    # A box whose bottom sits on the horizon has no ground answer.
    x, _ = SIM.object_distance((310, 230, 330, 240), real_height_m=1.5)
    assert x == pytest.approx(500 * 1.5 / 10)
    assert np.isnan(SIM.object_distance((310, 230, 330, 240))[0])


def test_cut_off_box_never_reported_farther_than_its_visible_bottom():
    bottom_row_distance = SIM.pixel_to_ground(np.array([[320, 480]]))[0, 0]
    x, _ = SIM.object_distance((100, 0, 540, 480), real_height_m=1.5)
    assert x == pytest.approx(500 * 1.5 / 480)
    assert x < bottom_row_distance


def test_sign_on_a_pole_uses_its_size_not_the_ground():
    x, y = SIM.object_distance((445, 100, 465, 120), real_height_m=0.6, on_ground=False)
    assert x == pytest.approx(500 * 0.6 / 20)
    assert y == pytest.approx(-(455 - 320) / 500 * 15.0)


def test_birds_eye_view_puts_paint_where_it_is():
    image = np.zeros((480, 640), np.uint8)
    target = np.array([[12.0, 1.8]])
    u, v = SIM.ground_to_pixel(target)[0].round().astype(int)
    image[v - 1:v + 2, u - 1:u + 2] = 255
    view = BirdsEyeView(x_max_m=30.0, y_max_m=6.0, pixels_per_metre=10.0)
    top = view.warp(image, SIM)
    row, column = np.unravel_index(np.argmax(top), top.shape)
    np.testing.assert_allclose([column, row], view.to_pixel(target)[0], atol=3)


def test_calibration_recovers_pitch_and_yaw_from_lane_lines():
    camera = SIM.with_pitch(-0.03)
    lines = []
    for y in (1.8, -1.8, -5.4):
        a, b = camera.ground_to_pixel(np.array([[5.0, y], [30.0, y]]))
        lines.append([*a, *b])
    u, v = vanishing_point(np.array(lines))
    assert u == pytest.approx(320.0, abs=1e-3)
    assert pitch_from_vanishing_row(v, camera.fy, camera.cy) == pytest.approx(-0.03)


@pytest.mark.parametrize("path", sorted(CAMERAS.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_camera_files_load(path):
    camera = CameraModel.from_yaml(path)
    assert 0 < camera.horizon_row < camera.height
    assert camera.height_m > 0
