"""Behaviour of the sign stack that must hold without datasets or network."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from perception.models.signnet import BACKGROUND_ID, INPUT_SIZE, SIGN_NAMES, SignNet
from perception.signs import (
    MIN_CLASS_CONFIDENCE, UNKNOWN_LABEL, SignPerception, classify_light_state, crop_sign, merge_boxes,
    sign_from_class, touches_edge,
)
from training.data import gtsdb
from training.data.gtsrb import SignCrop, split_by_track

BOX = (100, 100, 140, 140)
WEIGHTS = (Path("weights/sign_detector.pt"), Path("weights/sign_classifier.pt"))


# --- class id -> meaning --------------------------------------------------- #
@pytest.mark.parametrize("class_id, kind, limit", [
    (14, "stop", None), (13, "yield", None), (0, "speed_limit", 20), (1, "speed_limit", 30),
    (2, "speed_limit", 50), (5, "speed_limit", 80), (7, "speed_limit", 100), (8, "speed_limit", 120),
    (6, "other", None), (12, "other", None),
])
def test_official_class_ids_map_to_kinds(class_id, kind, limit):
    sign = sign_from_class(class_id, 0.99, 0.9, BOX)
    assert (sign.kind, sign.speed_limit_kmh, sign.label) == (kind, limit, SIGN_NAMES[class_id])
    assert sign.confidence == pytest.approx(0.99 * 0.9)


def test_background_is_not_a_sign():
    assert sign_from_class(BACKGROUND_ID, 0.99, 0.9, BOX) is None


def test_unsure_or_tiny_signs_never_become_actionable():
    unsure = sign_from_class(14, MIN_CLASS_CONFIDENCE - 0.01, 0.9, BOX)
    tiny = sign_from_class(1, 0.99, 0.9, (0, 0, 7, 7))
    for sign in (unsure, tiny):
        assert (sign.kind, sign.label, sign.speed_limit_kmh) == ("other", UNKNOWN_LABEL, None)


def test_crop_at_image_border_has_network_size():
    frame = np.zeros((480, 640, 3), np.uint8)
    for box in [(-5, -5, 20, 20), (630, 470, 650, 490), (10, 10, 11, 11)]:
        assert crop_sign(frame, box).shape == (INPUT_SIZE, INPUT_SIZE, 3)


def test_two_looks_at_one_sign_become_one_box():
    boxes = np.array([[10, 10, 30, 30], [11, 11, 31, 31], [100, 10, 120, 30]], np.float32)
    merged, confidences = merge_boxes(boxes, np.array([0.5, 0.9, 0.4], np.float32))
    assert merged.tolist() == [[11, 11, 31, 31], [100, 10, 120, 30]]
    assert confidences.tolist() == pytest.approx([0.9, 0.4])
    assert len(merge_boxes(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))[0]) == 0


def test_signs_cut_by_the_far_window_are_dropped():
    boxes = np.array([[50, 50, 60, 60], [120, 70, 140, 90]], np.float32)
    assert touches_edge(boxes, (50, 40, 300, 200)).tolist() == [True, False]


def test_signnet_output_shape():
    import torch
    assert SignNet().eval()(torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE)).shape == (2, 44)


def test_missing_weights_give_a_helpful_error():
    with pytest.raises(FileNotFoundError, match="Train them with"):
        SignPerception(detector_weights="weights/does_not_exist.pt")


# --- traffic lights -------------------------------------------------------- #
LAMP_BGR = {"red": (40, 40, 240), "yellow": (30, 190, 250), "green": (130, 230, 60)}


def draw_light(lit: tuple[str, ...], housing=(35, 35, 35), height=60) -> np.ndarray:
    """A frame with a vertical traffic light at x 100-124, y 50-(50+height)."""
    frame = np.full((200, 300, 3), (200, 160, 120), np.uint8)
    width = int(height * 0.4)
    frame[50:50 + height, 100:100 + width] = housing
    for i, colour in enumerate(("red", "yellow", "green")):
        centre = (100 + width // 2, 50 + int(height * (i + 0.5) / 3))
        bgr = LAMP_BGR[colour] if colour in lit else tuple(v // 5 for v in LAMP_BGR[colour])
        cv2.circle(frame, centre, max(1, int(height * 0.12)), bgr, -1)
    return frame


def light_box(height=60):
    return (100, 50, 100 + int(height * 0.4), 50 + height)


@pytest.mark.parametrize("state", ["red", "yellow", "green"])
@pytest.mark.parametrize("height", [18, 30, 60, 120])
@pytest.mark.parametrize("housing", [(35, 35, 35), (40, 170, 210)])     # black, US yellow
def test_light_states(state, height, housing):
    assert classify_light_state(draw_light((state,), housing, height), light_box(height))[0] == state


def test_light_horizontal_and_red_yellow():
    upright = draw_light(("green",))[50:110, 100:124]
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[20:44, 10:70] = upright.transpose(1, 0, 2)
    assert classify_light_state(frame, (10, 20, 70, 44))[0] == "green"
    assert classify_light_state(draw_light(("red", "yellow")), light_box())[0] == "red"


def test_light_unknown_when_off_or_not_a_light():
    assert classify_light_state(draw_light(()), light_box())[0] == "unknown"
    for bgr in [(200, 160, 120), (255, 255, 255), (0, 0, 0), (40, 160, 60), (30, 30, 230)]:
        frame = np.full((200, 300, 3), bgr, np.uint8)
        assert classify_light_state(frame, light_box())[0] == "unknown", bgr
    assert classify_light_state(draw_light(("red",)), (100, 50, 101, 52))[0] == "unknown"


def test_light_colour_in_wrong_place_is_not_trusted():
    flipped = draw_light(("red",))[::-1].copy()           # red glow in the green cell
    assert classify_light_state(flipped, (100, 90, 124, 150))[0] != "green"


# --- data preparation ------------------------------------------------------ #
@pytest.mark.parametrize("angle", [-13.0, -4.0, 6.5, 14.0])
def test_rotation_is_recovered_from_black_corners(angle):
    photo = np.random.default_rng(0).integers(60, 255, (416, 416, 3), np.uint8)
    # OpenCV's positive angle is counter-clockwise; ours is clockwise on screen.
    turn = cv2.getRotationMatrix2D((207.5, 207.5), -angle, 1.0)
    assert gtsdb.estimate_rotation(cv2.warpAffine(photo, turn, (416, 416))) == pytest.approx(angle, abs=0.5)
    assert gtsdb.estimate_rotation(photo) == 0.0


def test_box_survives_rotation_round_trip():
    cx, cy, w, h, angle = 300.0, 120.0, 20.0, 34.0, 11.0
    a = np.radians(angle)
    x, y = cx - 208, cy - 208
    rotated = (x * np.cos(a) - y * np.sin(a) + 208, x * np.sin(a) + y * np.cos(a) + 208,
               w * np.cos(a) + h * np.sin(a), w * np.sin(a) + h * np.cos(a))
    assert gtsdb.unrotate_box(*rotated, angle) == pytest.approx((cx, cy, w, h))


def test_tracks_never_cross_the_split():
    crops = [SignCrop(Path(f"{c}_{t}_{f}.png"), c, f"{c}_{t}", (50, 50), (5, 5, 45, 45))
             for c in range(43) for t in range(8) for f in range(3)]
    train, val = split_by_track(crops)
    assert not {c.track for c in train} & {c.track for c in val}
    assert {c.class_id for c in val} == set(range(43))
    assert len(train) + len(val) == len(crops)


# --- trained weights ------------------------------------------------------- #
@pytest.mark.skipif(not all(p.exists() for p in WEIGHTS), reason="sign weights not present")
def test_blank_frame_has_no_signs():
    assert SignPerception(device="cpu").detect(np.full((480, 640, 3), 128, np.uint8)) == []
