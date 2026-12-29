"""Tests for the segmentation network, its data code, its losses and its scores."""

import random
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from perception.models.segnet import SegNet, load_segnet, save_segnet
from perception.segmentation import (REPO_ROOT, SegmentationModel, fuse_batch_norms,
                                     network_size, resolve_weights)
from perception.types import SEG_EGO, SEG_LANE, SEG_ROAD
from training.data.comma10k import (Comma10kDataset, CropBatchSampler, decode_mask,
                                    random_window, route_of, shrink_mask, split_names)
from training.eval_segmentation import SegmentationScorer
from training.train_segmentation import compute_losses, learning_rate_factor

WEIGHTS = Path("weights/segmentation.pt")


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> Path:
    """An untrained but complete checkpoint: enough to test shapes and plumbing."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("seg") / "untrained.pt"
    save_segnet(SegNet(width=16, lane_width=8), path, step=3)
    return path


# --- network ---------------------------------------------------------------- #
def test_heads_have_the_documented_resolution():
    semantic, lane = SegNet(width=16, lane_width=8).eval()(torch.zeros(1, 3, 64, 96))
    assert semantic.shape == (1, 5, 16, 24)
    assert lane.shape == (1, 1, 32, 48)


def test_checkpoint_round_trip(tiny_checkpoint):
    model, metadata = load_segnet(tiny_checkpoint)
    assert metadata == {"step": 3}
    assert model.settings == {"width": 16, "lane_width": 8}


def test_fusing_batch_norms_keeps_the_output():
    torch.manual_seed(1)
    model = SegNet(width=16, lane_width=8)
    image = torch.randint(0, 255, (2, 3, 64, 64)).float()
    model(image)                        # give the batch norms non-trivial statistics
    model.eval()
    with torch.no_grad():
        before = model(image)
        fuse_batch_norms(model)
        after = model(image)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    for a, b in zip(before, after):
        assert torch.allclose(a, b, atol=1e-3)


# --- inference -------------------------------------------------------------- #
@pytest.mark.parametrize("height,width", [(480, 640), (720, 1280), (375, 1242), (101, 77)])
def test_predict_returns_the_frame_size(tiny_checkpoint, height, width):
    frame = np.random.default_rng(0).integers(0, 255, (height, width, 3), np.uint8)
    result = SegmentationModel(str(tiny_checkpoint), device="cpu").predict(frame)
    assert result.class_map.shape == result.lane_prob.shape == (height, width)
    assert result.class_map.dtype == np.uint8 and result.class_map.max() < 5
    assert result.lane_prob.dtype == np.float32
    assert 0.0 <= result.lane_prob.min() and result.lane_prob.max() <= 1.0


def test_network_size_keeps_aspect_ratio_in_multiples_of_32():
    assert network_size(480, 640, 512) == (384, 512)
    assert network_size(720, 1280, 512) == (288, 512)


def test_missing_weights_say_how_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_segmentation"):
        SegmentationModel(str(tmp_path / "none.pt"))


@pytest.mark.skipif(not WEIGHTS.exists(), reason="trained weights not present")
def test_trained_model_finds_painted_lines_on_a_drawn_road():
    """A sanity check that needs no dataset: grey road, two white lines."""
    frame = np.full((480, 640, 3), (200, 170, 140), np.uint8)              # sky
    frame[240:] = (60, 110, 70)                                            # grass
    cv2.fillPoly(frame, [np.array([[310, 240], [330, 240], [760, 480], [-120, 480]])],
                 (95, 95, 95))
    left = np.array([[317, 244], [319, 244], [120, 480], [100, 480]])
    right = np.array([[321, 244], [323, 244], [540, 480], [520, 480]])
    paint = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(paint, [left, right], 1)
    frame[paint == 1] = (235, 235, 235)
    result = SegmentationModel(str(WEIGHTS), device="cpu").predict(cv2.GaussianBlur(frame, (3, 3), 0))
    near = np.zeros_like(paint, bool)
    near[300:420] = True
    assert result.lane_prob[near & (paint == 1)].mean() > 0.5
    assert result.lane_prob[near & (cv2.dilate(paint, np.ones((15, 15))) == 0)].mean() < 0.05
    assert (result.class_map[320:400, 300:340] == SEG_ROAD).mean() > 0.8


# --- data ------------------------------------------------------------------- #
def test_split_shares_no_route():
    names = ["0001_carA_2018-01-01--00-00-00_1_19.png",     # validation
             "0002_carA_2018-01-01--00-00-00_4_20.png",     # same drive: dropped
             "0003_carA_2018-02-02--00-00-00_1_21.png",
             "0004_carB_2018-01-01--00-00-00_1_30.png"]
    train, val = split_names(names)
    assert val == names[:1]
    assert train == names[2:]
    assert not {route_of(n) for n in train} & {route_of(n) for n in val}


def test_decode_mask_maps_colours_and_rejects_unknown_ones():
    mask = np.array([[[0x20, 0x20, 0x40], [0, 0, 255], [0xFF, 0, 0xCC]]], np.uint8)   # BGR
    assert decode_mask(mask).tolist() == [[SEG_ROAD, SEG_LANE, SEG_EGO]]
    mask[0, 0] = (1, 2, 3)
    with pytest.raises(ValueError, match="unknown"):
        decode_mask(mask)


def test_shrinking_keeps_a_one_pixel_line():
    ids = np.zeros((100, 100), np.uint8)
    ids[:, 51] = SEG_LANE                         # "nearest" at half size reads even columns
    small, coverage = shrink_mask(ids, (50, 50))
    assert (small[:, 25] == SEG_LANE).all()
    assert coverage[0, 25] == pytest.approx(128, abs=1)
    assert coverage[0, 24] == 0


def test_random_window_stays_inside_and_keeps_the_aspect():
    rng = random.Random(0)
    for _ in range(200):
        x, y, w, h = random_window(rng, (256, 448))
        assert x >= 0 and y >= 0 and x + w <= 640 and y + h <= 480
        assert w / h == pytest.approx(448 / 256, rel=0.02)


def test_dataset_flips_and_crops_image_and_labels_together(tmp_path):
    """Bright pixels are painted exactly where the label says lane."""
    for folder in ("images", "labels", "lanes"):
        (tmp_path / folder).mkdir()
    label = np.zeros((480, 640), np.uint8)
    label[:, 150:200] = SEG_LANE
    image = np.where(label[..., None] == SEG_LANE, 255, 0).astype(np.uint8).repeat(3, 2)
    cv2.imwrite(str(tmp_path / "images/a.jpg"), image)
    cv2.imwrite(str(tmp_path / "labels/a.png"), label)
    cv2.imwrite(str(tmp_path / "lanes/a.png"), (label == SEG_LANE).astype(np.uint8) * 255)
    (tmp_path / "train.txt").write_text("a\n")
    data = Comma10kDataset(tmp_path, "train")
    seen_sides = set()
    for seed in range(12):
        picture, ids, lane = data[(0, (256, 448), seed)]
        assert picture.shape == (3, 256, 448) and picture.dtype == torch.uint8
        painted = ids == SEG_LANE
        if painted.float().mean() < 0.02:
            continue
        brightness = picture.float().mean(0)
        assert brightness[painted].mean() > brightness[~painted].mean() + 40
        assert lane[painted].mean() > 0.8
        seen_sides.add(bool(torch.nonzero(painted)[:, 1].float().mean() > 224))
    assert seen_sides == {True, False}


def test_batches_share_one_crop_shape():
    shapes = [(256, 448), (320, 448)]
    batches = list(CropBatchSampler(20, 4, shapes, seed=0))
    assert len(batches) == 5
    assert all(len({shape for _, shape, _ in batch}) == 1 for batch in batches)
    assert sorted(i for batch in batches for i, _, _ in batch) == list(range(20))


# --- losses, schedule, scores ------------------------------------------------ #
def test_losses_are_low_for_a_right_answer_and_high_for_a_wrong_one():
    labels = torch.zeros(1, 32, 32, dtype=torch.long)
    labels[:, :, 8:16] = SEG_LANE
    lane = (labels == SEG_LANE).float()
    weights = torch.ones(5)
    scores = torch.nn.functional.one_hot(labels[:, ::4, ::4], 5).permute(0, 3, 1, 2) * 20.0
    lane_scores = (lane[:, None, ::2, ::2] - 0.5) * 40
    right = compute_losses(scores, lane_scores, labels, lane, weights)
    wrong = compute_losses(-scores, -lane_scores, labels, lane, weights)
    assert right.lane_dice < 0.2 < 0.9 < wrong.lane_dice
    assert right.total < 0.2 * wrong.total


def test_learning_rate_rises_then_falls():
    assert learning_rate_factor(0.0) < 0.05
    assert learning_rate_factor(0.05) == pytest.approx(1.0)
    assert learning_rate_factor(1.0) == pytest.approx(0.01)


def test_scorer_tolerates_a_two_pixel_shift_but_not_a_ten_pixel_one():
    truth = np.zeros((100, 100), np.uint8)
    truth[:, 50:52] = SEG_LANE

    def f1_and_iou(shift: int) -> tuple[float, float]:
        prob = np.roll(truth, shift, axis=1).astype(np.float32)
        scorer = SegmentationScorer(tolerance=3)
        scorer.add(truth, prob, truth)
        lane = scorer.summary()["lane_head"]
        return lane["f1"], lane["iou"]

    assert f1_and_iou(0) == (1.0, 1.0)
    assert f1_and_iou(2) == (1.0, 0.0)      # raw IoU calls a 2 px shift a total miss
    assert f1_and_iou(10) == (0.0, 0.0)


def test_weights_are_found_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if (REPO_ROOT / "weights" / "segmentation.pt").exists():
        assert resolve_weights("weights/segmentation.pt").is_file()
    (tmp_path / "mine.pt").touch()
    assert resolve_weights("mine.pt").is_file()              # the current folder comes first
    with pytest.raises(FileNotFoundError, match="train_segmentation"):
        resolve_weights("weights/absent.pt")
