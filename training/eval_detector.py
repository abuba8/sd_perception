"""Score detectors on real held-out images: stock COCO weights against ours.

Four sets, none of which the fine-tuned model has seen:

kitti   KITTI val, sequence-disjoint from training, human labels.
voc     VOC2007 val images with road users, human labels. Ordinary photos: did
        the network forget large, close objects?
coco    the half of coco128 that was kept out of training, human labels. Small,
        and stock YOLO11 was trained on these very images, so it is flattered.
comma   comma10k val drives, labelled by the YOLO11s teacher. This measures
        *agreement with the teacher*, not truth, and favours the student that
        was trained by it. It is the only sizeable check on traffic lights.

kitti, voc and comma are divided into *dev*, on which we chose the blend factor
and thresholds, and *test*, on which nothing was chosen. KITTI dev and test
frames can come from the same drive (the drive ids are not in the archive).

Detections come from ``RoadUserDetector.detect``, so the scores include our
class mapping and non-maximum suppression: the thing we ship is what we test.

    python -m training.eval_detector
    python -m training.eval_detector --lights
    python -m training.eval_detector --latency --threads 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from perception.detector import DETECTOR_CLASSES, REPO_ROOT, RoadUserDetector
from perception.types import CLASS_TRAFFIC_LIGHT
from perception.utils import get_logger
from training.data.detector_mix import box_iou, coco128_frames, comma_frames
from training.data.kitti import DATASETS, LabelledFrame, load_frame, split_ids
from training.data.voc import road_user_images
from training.detector_teacher import merge_riders

_logger = get_logger(__name__)

DEV_EVERY = 8             # every 8th KITTI/VOC val image is dev, the rest test
COMMA_DEV = 150           # the first so many comma10k val images are dev
MIN_COUNT = 20            # classes with fewer objects stay out of the mean
IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05)
EVAL_CONF = 0.005         # keep nearly everything: AP needs the full PR curve
OPERATING_CONF = 0.35     # the default of RoadUserDetector

Boxes = tuple[np.ndarray, np.ndarray, np.ndarray]    # boxes, classes, scores


def load_set(name: str, part: str) -> list[LabelledFrame]:
    """The "dev" or "test" part of a held-out set."""
    if name == "coco":
        return coco128_frames("val")
    if name == "comma":
        frames = comma_frames("comma_val")
        return frames[:COMMA_DEV] if part == "dev" else frames[COMMA_DEV:]
    frames = road_user_images("val") if name == "voc" else map(load_frame, split_ids("val"))
    return [f for i, f in enumerate(frames) if (i % DEV_EVERY == 0) == (part == "dev")]


def run_detector(detector: RoadUserDetector, frames: list[LabelledFrame],
                 threads: int, merge: bool = False) -> list[Boxes]:
    """Detect on every frame, optionally pairing riders with bicycles."""
    detector.detect(np.zeros((64, 64, 3), np.uint8))
    torch.set_num_threads(threads)              # ultralytics resets it on first use
    results = []
    for frame in frames:
        found = detector.detect(cv2.imread(str(frame.path)))
        boxes = np.array([d.bbox for d in found], float).reshape(-1, 4)
        classes = np.array([d.class_id for d in found], int)
        scores = np.array([d.confidence for d in found], float)
        results.append(merge_riders(boxes, classes, scores) if merge
                       else (boxes, classes, scores))
    return results


def match_image(boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray,
                ignore: np.ndarray, threshold: float) -> np.ndarray:
    """Outcome per detection: 1 true positive, 0 false positive, -1 ignored.

    Greedy, as in COCO: the most confident detection picks first, takes the
    free ground-truth box it overlaps most, and each box can be taken once.
    A detection that misses but lies mostly in an ignore region does not count.
    """
    outcome = np.zeros(len(boxes), int)
    iou = box_iou(boxes, truth)
    free = np.ones(len(truth), bool)
    for d in np.argsort(-scores):
        candidates = np.where(free, iou[d], -1.0)
        if len(truth) and candidates.max() >= threshold:
            free[candidates.argmax()] = False
            outcome[d] = 1
        elif len(ignore):
            top_left = np.maximum(boxes[d, :2], ignore[:, :2])
            overlap = np.minimum(boxes[d, 2:], ignore[:, 2:]) - top_left
            area = (boxes[d, 2:] - boxes[d, :2]).prod()
            if (overlap.clip(0).prod(axis=1) > 0.5 * area).any():
                outcome[d] = -1
    return outcome


def average_precision(outcome: np.ndarray, scores: np.ndarray, n_truth: int) -> float:
    """Area under the precision-recall curve, 101-point COCO interpolation."""
    counted = outcome >= 0
    order = np.argsort(-scores[counted], kind="stable")
    hits = outcome[counted][order]
    if n_truth == 0:
        return float("nan")
    if len(hits) == 0:
        return 0.0
    true_positives = np.cumsum(hits)
    recall = true_positives / n_truth
    precision = true_positives / np.arange(1, len(hits) + 1)
    # Interpolated precision at recall r: the best precision at any recall >= r.
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.append(envelope, 0.0)[index].mean())


def score(frames: list[LabelledFrame], detections: list[Boxes]) -> dict:
    """Per-class AP50, AP50-95, and precision/recall at the default threshold."""
    report: dict[str, dict] = {}
    for class_id, name in enumerate(DETECTOR_CLASSES):
        n_truth = int(sum((f.classes == class_id).sum() for f in frames))
        if n_truth == 0:
            continue
        aps, operating = [], (0.0, 0.0)
        for threshold in IOU_THRESHOLDS:
            outcomes, scores = [], []
            for frame, (boxes, classes, confidence) in zip(frames, detections):
                mine = classes == class_id
                outcomes.append(match_image(boxes[mine], confidence[mine],
                                            frame.boxes[frame.classes == class_id],
                                            frame.ignore, threshold))
                scores.append(confidence[mine])
            outcome, confidence = np.concatenate(outcomes), np.concatenate(scores)
            aps.append(average_precision(outcome, confidence, n_truth))
            if threshold == IOU_THRESHOLDS[0]:
                used = outcome[(confidence >= OPERATING_CONF) & (outcome >= 0)]
                operating = (float(used.mean()) if len(used) else 0.0,
                             float(used.sum() / n_truth))
        report[name] = {"n": n_truth, "ap50": round(aps[0], 3),
                        "ap50_95": round(float(np.mean(aps)), 3),
                        "precision": round(operating[0], 3),
                        "recall": round(operating[1], 3)}
    counted = [r for r in report.values() if r["n"] >= MIN_COUNT]
    report["mean"] = {key: round(float(np.mean([r[key] for r in counted])), 3)
                      for key in ("ap50", "ap50_95", "precision", "recall")}
    report["mean"]["images"] = len(frames)
    return report


def light_recall(frames: list[LabelledFrame], detections: list[Boxes]) -> dict:
    """Precision, and recall by height in pixels, for traffic lights.

    A light counts as found at IoU 0.3: one pixel of error on a 5x10 box already
    costs a third of the IoU, and finding the light is what matters.
    """
    light = DETECTOR_CLASSES.index(CLASS_TRAFFIC_LIGHT)
    heights, found, outcomes = [], [], []
    for frame, (boxes, classes, scores) in zip(frames, detections):
        truth = frame.boxes[frame.classes == light]
        mine = boxes[classes == light]
        outcomes.append(match_image(mine, scores[classes == light], truth, frame.ignore, 0.3))
        heights.extend(truth[:, 3] - truth[:, 1])
        found.extend(box_iou(truth, mine).max(axis=1, initial=0) >= 0.3)
    outcome, tall, hit = np.concatenate(outcomes), np.array(heights), np.array(found)
    report = {"precision": round(float((outcome == 1).sum() / max(1, (outcome >= 0).sum())), 3)}
    for low, high in ((0, 10), (10, 20), (20, 999)):
        size = (tall >= low) & (tall < high)
        report[f"recall_{low}_{high}px"] = [int(hit[size].sum()), int(size.sum())]
    return report


def compare_light_settings(weights: str, device: str, part: str, threads: int) -> dict:
    """What the lower threshold and the zoomed pass buy, on comma10k."""
    frames, report = load_set("comma", part), {}
    for zoom in (False, True):
        for light_conf in (0.35, 0.25, 0.15):
            detector = RoadUserDetector(weights, device, light_conf=light_conf,
                                        zoom_lights=zoom)
            key = f"zoom={zoom} light_conf={light_conf}"
            report[key] = light_recall(frames, run_detector(detector, frames, threads))
            print(key, report[key])
    return report


def measure_latency(weights: str, device: str, threads: int) -> dict[str, dict]:
    """Time detect() on a 640x480 photo, the size of a game frame.

    The minimum approximates an idle machine; the median includes whatever else
    was running.
    """
    frame = cv2.resize(cv2.imread(str(load_frame(split_ids("val")[0]).path)), (640, 480))
    report = {}
    for imgsz, zoom in ((640, True), (640, False), (480, False)):
        detector = RoadUserDetector(weights, device, imgsz=imgsz, zoom_lights=zoom)
        times = []
        for _ in range(45):
            start = time.perf_counter()
            detector.detect(frame)
            times.append((time.perf_counter() - start) * 1000)
            torch.set_num_threads(threads)      # ultralytics resets it on first use
        timed = times[5:]                       # the first calls warm up caches
        report[f"imgsz={imgsz} zoom={zoom}"] = {"median_ms": round(float(np.median(timed)), 1),
                                    "min_ms": round(min(timed), 1), "threads": threads}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stock", default=str(DATASETS / "pretrained" / "yolo11n.pt"))
    parser.add_argument("--weights", default=str(REPO_ROOT / "weights" / "detector.pt"))
    parser.add_argument("--sets", nargs="+", default=["voc", "comma", "coco", "kitti"])
    parser.add_argument("--part", choices=("dev", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--lights", action="store_true", help="only compare light settings")
    parser.add_argument("--latency", action="store_true", help="only measure speed")
    parser.add_argument("--out", default=str(REPO_ROOT / "reports" / "detector.json"))
    args = parser.parse_args()

    out = Path(args.out)
    report = json.loads(out.read_text()) if out.exists() else {}
    if args.lights:
        report[f"lights_{args.part}"] = compare_light_settings(
            args.weights, args.device, args.part, args.threads)
        out.write_text(json.dumps(report, indent=2) + "\n")
        return
    if args.latency:
        report["latency"] = measure_latency(args.weights, args.device, args.threads)
        print(report["latency"])
        out.write_text(json.dumps(report, indent=2) + "\n")
        return
    for label, weights in (("stock", args.stock), ("fine_tuned", args.weights)):
        detector = RoadUserDetector(weights, args.device, conf=EVAL_CONF,
                                    light_conf=EVAL_CONF, imgsz=args.imgsz)
        for name in args.sets:
            frames = load_set(name, args.part)
            # The stock model reports riders the COCO way, as person + bicycle.
            # Pairing them first is the fair comparison with KITTI's cyclists.
            detections = run_detector(detector, frames, args.threads,
                                      merge=label == "stock")
            result = score(frames, detections)
            report.setdefault(f"{name}_{args.part}@{args.imgsz}", {})[label] = result
            print(f"\n{name}@{args.imgsz} {label}")
            for row, values in result.items():
                print(f"  {row:14s} {values}")
            out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
