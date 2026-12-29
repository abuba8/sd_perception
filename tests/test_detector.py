"""Tests for the road-user detector and the code that trains and scores it."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import ASSETS

from perception.detector import (
    DETECTOR_CLASSES,
    REPO_ROOT,
    RoadUserDetector,
    build_class_map,
    merge_lights,
    resolve_weights,
)
from perception.types import Detection
from training.blend_detector import blend
from training.data.detector_mix import add_teacher, crop
from training.data.kitti import DATASETS, LabelledFrame
from training.detector_model import adapt_to_road_users
from training.detector_teacher import merge_riders
from training.eval_detector import average_precision, match_image

CAR, TRUCK, PEDESTRIAN, CYCLIST, LIGHT = range(5)
STOCK = DATASETS / "pretrained" / "yolo11n.pt"
BUS_FRAME = cv2.imread(str(ASSETS / "bus.jpg"))
WEIGHTS = REPO_ROOT / "weights" / "detector.pt"
needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="no detector weights")


def named(names: dict[int, str]) -> dict[str, str]:
    """The class map with ids replaced by names on both sides."""
    return {names[k]: DETECTOR_CLASSES[v] for k, v in build_class_map(names).items()}


def test_coco_names_map_and_unrelated_classes_are_dropped():
    names = {0: "person", 1: "bicycle", 5: "bus", 9: "traffic light", 46: "banana"}
    assert named(names) == {"person": "pedestrian", "bicycle": "cyclist",
                            "bus": "truck", "traffic light": "traffic_light"}


def test_our_own_names_map_to_themselves():
    names = dict(enumerate(DETECTOR_CLASSES))
    assert build_class_map(names) == {i: i for i in names}


def test_weights_without_road_users_are_rejected():
    with pytest.raises(ValueError):
        build_class_map({0: "banana"})


def test_missing_weights_fail_loudly():
    with pytest.raises(FileNotFoundError):
        resolve_weights("weights/does_not_exist.pt")


@needs_weights
def test_detects_a_real_street_photo_within_the_contract():
    """bus.jpg ships with ultralytics: one bus and four people."""
    detections = RoadUserDetector(device="cpu").detect(BUS_FRAME)
    names = [d.class_name for d in detections]
    assert names.count("truck") == 1
    assert names.count("pedestrian") >= 3
    height, width = BUS_FRAME.shape[:2]
    for d in detections:
        assert d.class_name == DETECTOR_CLASSES[d.class_id]
        assert 0.35 <= d.confidence <= 1.0
        x1, y1, x2, y2 = d.bbox
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert all(isinstance(v, int) for v in d.bbox)


@needs_weights
def test_blank_frame_has_no_detections():
    assert RoadUserDetector(device="cpu").detect(np.full((480, 640, 3), 114, np.uint8)) == []


def light(x1, y1, x2, y2, confidence=0.5) -> Detection:
    return Detection(LIGHT, "traffic_light", confidence, (x1, y1, x2, y2))


def test_zoomed_lights_are_added_once():
    near = [light(100, 100, 108, 120)]
    same, new = light(101, 104, 107, 118), light(200, 100, 204, 110, 0.9)
    assert merge_lights(near, [same, new]) == [new, near[0]]


@pytest.mark.skipif(not STOCK.exists(), reason="no stock weights")
def test_blend_ends_are_the_two_models():
    tuned = adapt_to_road_users(load_checkpoint(str(STOCK))[0])
    for value in tuned.state_dict().values():
        if value.is_floating_point():
            value += 1.0
    for alpha in (0.0, 0.25, 1.0):
        stock = adapt_to_road_users(load_checkpoint(str(STOCK))[0])
        before = stock.model[0].conv.weight.clone()
        mixed = blend(stock, tuned, alpha).model[0].conv.weight
        torch.testing.assert_close(mixed, before + alpha)


# --- training helpers ------------------------------------------------------- #
def test_rider_and_bicycle_become_one_cyclist():
    boxes = np.array([[100, 50, 140, 150], [90, 90, 150, 170], [300, 50, 340, 150]], float)
    classes = np.array([PEDESTRIAN, CYCLIST, PEDESTRIAN])
    out_boxes, out_classes, out_scores = merge_riders(boxes, classes, np.array([.9, .6, .8]))
    assert out_classes.tolist() == [PEDESTRIAN, CYCLIST]
    assert out_boxes[1].tolist() == [90, 50, 150, 170]
    assert out_scores.tolist() == [.8, .9]


def test_parked_bicycle_is_dropped():
    _, classes, _ = merge_riders(np.array([[0, 0, 50, 50.]]), np.array([CYCLIST]), np.ones(1))
    assert len(classes) == 0


def frame(boxes, classes, ignore=()) -> LabelledFrame:
    return LabelledFrame(Path("x"), (640, 480), np.array(boxes, float).reshape(-1, 4),
                         np.array(classes, int), np.array(ignore, float).reshape(-1, 4))


def test_teacher_adds_missing_classes_but_humans_win():
    human = frame([[0, 0, 100, 100]], [CAR])
    rows = np.array([[2, 2, 100, 100, .9, CAR],        # already labelled
                     [200, 0, 220, 50, .9, LIGHT],     # new and sure
                     [300, 0, 320, 50, .2, LIGHT],     # new, unsure
                     [400, 0, 450, 50, .9, CAR]])      # new, but not its business
    merged = add_teacher(human, rows, may_label=[LIGHT])
    assert merged.classes.tolist() == [CAR, LIGHT]
    assert sorted(merged.ignore[:, 0]) == [300, 400]


def test_doubtful_teacher_trucks_are_not_labels():
    rows = np.array([[0, 0, 50, 50, .5, CAR], [0, 0, 50, 48, .7, TRUCK],    # SUV, twice
                     [100, 0, 150, 50, .7, TRUCK],                          # pickup
                     [200, 0, 300, 90, .9, TRUCK]])                         # lorry
    merged = add_teacher(frame([], []), rows, may_label=[CAR, TRUCK])
    assert merged.classes.tolist() == [CAR, TRUCK]
    assert merged.boxes[:, 0].tolist() == [0, 200]
    assert merged.ignore[:, 0].tolist() == [100]


def test_crop_scales_boxes_and_drops_cut_off_ones():
    image = np.zeros((100, 200, 3), np.uint8)
    boxes = np.array([[100, 20, 140, 60], [60, 20, 110, 60.]])   # second: 1/5 inside
    window, kept, classes = crop(image, boxes, np.array([0, 1]), 0.5, 50, 0, 50, 50)
    assert window.shape == (50, 50, 3)
    assert kept.tolist() == [[0, 10, 20, 30]] and classes.tolist() == [0]


def test_average_precision_on_a_hand_worked_case():
    # Ranked hit, miss, hit with 2 objects: precision 1 up to recall 0.5 (51 of
    # the 101 sample points), then 2/3 up to recall 1.
    scores = np.array([.9, .8, .7])
    ap = average_precision(np.array([1, 0, 1]), scores, 2)
    assert ap == pytest.approx((51 * 1 + 50 * 2 / 3) / 101)
    # An ignored detection leaves the curve untouched.
    assert average_precision(np.array([1, -1, 1]), scores, 2) == pytest.approx(1.0)


def test_each_object_can_be_found_only_once():
    truth = np.array([[0, 0, 10, 10.]])
    twice = np.array([[0, 0, 10, 10.], [0, 0, 10, 9.]])
    outcome = match_image(twice, np.array([.5, .9]), truth, np.empty((0, 4)), 0.5)
    assert outcome.tolist() == [0, 1]


@pytest.mark.skipif(not STOCK.exists(), reason="no stock weights")
def test_class_surgery_keeps_the_pretrained_scores():
    stock, adapted = load_checkpoint(str(STOCK))[0], load_checkpoint(str(STOCK))[0]
    light = [i for i, n in stock.names.items() if n == "traffic light"][0]
    adapt_to_road_users(adapted)
    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        before, after = stock.eval()(image)[0], adapted.eval()(image)[0]
    # Output rows: 4 box coordinates, then one row per class.
    torch.testing.assert_close(after[:, :4], before[:, :4])
    torch.testing.assert_close(after[:, 4 + LIGHT], before[:, 4 + light])
