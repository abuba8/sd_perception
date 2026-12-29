"""Score a segmentation checkpoint on the held-out comma10k frames.

Everything goes through ``SegmentationModel.predict``, the code the car runs,
so resizing losses are part of the score. Labels are the stored 640x480 ones.

Default command (writes reports/segmentation.json and sample pictures)::

    python -m training.eval_segmentation

``--images DIR`` instead draws predictions for a folder of unlabelled pictures.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from perception.segmentation import SegmentationModel
from perception.types import SEG_CLASS_NAMES, SEG_LANE, SegmentationResult
from perception.utils import get_logger
from training.data.comma10k import DEFAULT_ROOT, NUM_CLASSES, Comma10kDataset, car_of

_logger = get_logger("eval_segmentation")

LANE_THRESHOLD = 0.5
TOLERANCE_PX = 3               # at 640 px frame width: about 0.3 degrees
NIGHT_BRIGHTNESS = 50          # mean grey level (0..255) below which it is night

# BGR colours for the pictures: road, lane, undrivable, movable, own car.
PALETTE = np.array([[160, 110, 60], [0, 0, 255], [70, 70, 70], [0, 200, 80], [200, 0, 160]],
                   np.uint8)


def ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


class SegmentationScorer:
    """Accumulates pixel counts over frames, then turns them into scores.

    Counts are summed over the whole set before dividing. Averaging per-frame
    scores would give an empty night road as much say as a busy junction.
    """

    def __init__(self, threshold: float = LANE_THRESHOLD, tolerance: int = TOLERANCE_PX) -> None:
        self.threshold = threshold
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
        self.confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)   # [truth, predicted]
        self.lane_pixels = np.zeros(3, np.int64)     # intersection, predicted, true
        self.lane_near = np.zeros(2, np.int64)       # predicted near truth, truth near predicted
        self.frames = 0

    def add(self, class_map: np.ndarray, lane_prob: np.ndarray, labels: np.ndarray) -> None:
        self.confusion += np.bincount(
            labels.ravel().astype(np.int64) * NUM_CLASSES + class_map.ravel(),
            minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        predicted = (lane_prob >= self.threshold).astype(np.uint8)
        truth = (labels == SEG_LANE).astype(np.uint8)
        count = cv2.countNonZero
        self.lane_pixels += [count(predicted & truth), count(predicted), count(truth)]
        # A pixel counts as matched when the other mask has paint within the
        # tolerance; growing a mask by a disc of that radius tests exactly this.
        self.lane_near += [count(predicted & cv2.dilate(truth, self.kernel)),
                           count(truth & cv2.dilate(predicted, self.kernel))]
        self.frames += 1

    def summary(self) -> dict:
        hit = np.diag(self.confusion)
        union = self.confusion.sum(0) + self.confusion.sum(1) - hit
        iou = {name: ratio(hit[i], union[i]) for i, name in enumerate(SEG_CLASS_NAMES)}
        both, predicted, true = self.lane_pixels
        precision = ratio(self.lane_near[0], predicted)
        recall = ratio(self.lane_near[1], true)
        return {
            "frames": self.frames,
            "iou": iou,
            "mean_iou": float(np.mean(list(iou.values()))),
            "pixel_accuracy": ratio(hit.sum(), self.confusion.sum()),
            "lane_head": {
                "iou": ratio(both, predicted + true - both),
                "precision": precision,
                "recall": recall,
                "f1": ratio(2 * precision * recall, precision + recall),
            },
        }


def draw_segmentation(frame_bgr: np.ndarray, result: SegmentationResult) -> np.ndarray:
    """Tint the frame by class; paint lane-head pixels in yellow on top."""
    picture = cv2.addWeighted(frame_bgr, 0.6, PALETTE[result.class_map], 0.4, 0)
    picture[result.lane_prob >= LANE_THRESHOLD] = (0, 255, 255)
    return picture


def contact_sheet(rows: list[list[np.ndarray]], cell_width: int = 400) -> np.ndarray:
    """Tile pictures of one common shape into a grid."""
    height, width = rows[0][0].shape[:2]
    size = (cell_width, round(cell_width * height / width))
    return np.vstack([np.hstack([cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in row])
                      for row in rows])


def measure_latency(model: SegmentationModel, frame: np.ndarray, repeats: int = 40) -> dict:
    """Milliseconds per ``predict`` call after a short warm-up."""
    times = []
    for i in range(repeats + 5):
        start = time.perf_counter()
        model.predict(frame)
        if i >= 5:
            times.append((time.perf_counter() - start) * 1000)
    return {"median": float(np.median(times)), "best": float(min(times)),
            "frame": f"{frame.shape[1]}x{frame.shape[0]}", "threads": torch.get_num_threads()}


def evaluate(model: SegmentationModel, data: Comma10kDataset, train_cars: set[str]) -> dict:
    """Scores for all frames and for the slices that tell us where it fails."""
    scorers = {name: SegmentationScorer()
               for name in ("all", "day", "night", "unseen_cars")}
    sweep = {t: SegmentationScorer(threshold=t) for t in (0.3, 0.4, 0.6, 0.7)}
    for i, name in enumerate(data.names):
        frame, labels, _ = data.load(i)
        result = model.predict(frame)
        groups = ["all", "night" if frame.mean() < NIGHT_BRIGHTNESS else "day"]
        if car_of(name) not in train_cars:
            groups.append("unseen_cars")
        for group in groups:
            scorers[group].add(result.class_map, result.lane_prob, labels)
        for scorer in sweep.values():
            scorer.add(result.class_map, result.lane_prob, labels)
    report = {name: scorer.summary() for name, scorer in scorers.items()}
    report["lane_threshold_sweep"] = {str(t): s.summary()["lane_head"] for t, s in sweep.items()}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the segmentation model.")
    parser.add_argument("--weights", default="weights/segmentation.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--images", type=Path, help="draw predictions for this folder instead")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--input-width", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    model = SegmentationModel(args.weights, args.device, args.input_width)

    if args.images:
        for path in sorted(p for p in args.images.iterdir() if p.suffix in (".jpg", ".png")):
            frame = cv2.imread(str(path))
            picture = draw_segmentation(frame, model.predict(frame))
            cv2.imwrite(str(args.out / f"{path.stem}_seg.jpg"), picture)
        return

    data = Comma10kDataset(args.data, "val")
    train_cars = {car_of(n) for n in Comma10kDataset(args.data, "train").names}
    report = {"weights": {**model.metadata, "input_width": args.input_width},
              **evaluate(model, data, train_cars),
              "latency_ms": measure_latency(model, data.load(0)[0])}
    (args.out / "segmentation.json").write_text(json.dumps(report, indent=2) + "\n")

    # Pictures: evenly spaced through the set, not picked by quality.
    chosen = np.linspace(0, len(data) - 1, 9).astype(int)
    frames = [data.load(i)[0] for i in chosen]
    tiles = [draw_segmentation(f, model.predict(f)) for f in frames]
    sheet = contact_sheet([tiles[i:i + 3] for i in range(0, 9, 3)])
    cv2.imwrite(str(args.out / "segmentation_val.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    for group in ("all", "day", "night", "unseen_cars"):
        s = report[group]
        _logger.info("%-11s n=%d mIoU %.3f lane IoU %.3f F1 %.3f", group, s["frames"],
                     s["mean_iou"], s["lane_head"]["iou"], s["lane_head"]["f1"])
    _logger.info("latency %s", report["latency_ms"])


if __name__ == "__main__":
    main()
