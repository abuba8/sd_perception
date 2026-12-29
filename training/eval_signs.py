"""Measure the sign stack on held-out real images and write reports/signs.json.

    python -m training.eval_signs [--threads 2]

Held-out data (never used for training):
* GTSRB official Test set, 12,630 crops           -> stage 2 alone
* GTSDB test photos, 117 photos with 190 signs    -> stage 1 alone, both stages
* "stop composites": unseen GTSRB Test stop signs blended into GTSDB test
  photos at 15-60 px. Half synthetic, but it gives enough stop signs to compare
  with the stock COCO detector, which GTSDB alone does not.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from perception.models.signnet import (
    BACKGROUND_ID, NUM_SIGN_CLASSES, SPEED_LIMITS_KMH, STOP_ID, YIELD_ID,
)
from perception.signs import MIN_CLASS_CONFIDENCE, SignPerception, classify_light_state
from perception.utils import get_logger
from training.data import gtsdb, gtsrb
from training.train_sign_classifier import HARD_NEGATIVES, background_crops, full_frame_rois, predict_probabilities
from training.train_sign_detector import TILE_ROOT, paste_sign

_logger = get_logger(__name__)

ACTIONABLE_IDS = np.array([STOP_ID, YIELD_ID, *SPEED_LIMITS_KMH])
COCO_STOP_SIGN = 11
LIGHT_LABELS = Path(__file__).parent / "data/traffic_light_labels.json"
# GTSDB's four categories, expressed as GTSRB class ids.
CATEGORY_OF_CLASS = {
    **dict.fromkeys((0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16), "prohibitory"),
    **dict.fromkeys(range(33, 41), "mandatory"),
    **dict.fromkeys((11, *range(18, 32)), "danger"),
    **dict.fromkeys((6, 12, 13, 14, 17, 32, 41, 42), "other"),
}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in ``a`` with every box in ``b``."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return overlap / (area_a[:, None] + area_b[None] - overlap)


def match(found: np.ndarray, truth: np.ndarray, min_iou: float) -> list[tuple[int, int]]:
    """Greedy one-to-one matching, best overlap first. Returns (found, truth) pairs."""
    if len(found) == 0 or len(truth) == 0:
        return []
    iou = iou_matrix(found, truth)
    pairs = []
    while iou.max() >= min_iou:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        pairs.append((int(i), int(j)))
        iou[i, :] = iou[:, j] = -1
    return pairs


def test_photos() -> list[tuple[str, np.ndarray, list[dict]]]:
    return [(name, cv2.imread(str(gtsdb.DEFAULT_OUTPUT / "images" / f"{name}.jpg")), entry["boxes"])
            for name, entry in gtsdb.load_index().items() if entry["split"] == "test"]


def evaluate_detector(signs: SignPerception, weights: str) -> dict:
    """Stage 1 on whole test photos: mAP plus recall by sign size."""
    from ultralytics import YOLO

    box = YOLO(weights).val(data=str(TILE_ROOT / "data.yaml"), split="test", imgsz=832, batch=4,
                            device="cpu", workers=0, plots=False, verbose=False).box
    hits: list[tuple[float, bool]] = []            # (sign width, was it found?)
    detections = correct = 0
    for _, photo, boxes in test_photos():
        truth = np.array([b["bbox"] for b in boxes])
        found, _ = signs.find_boxes(photo)
        pairs = match(found, truth, 0.4)
        matched = {j for _, j in pairs}
        hits += [(truth[j, 2] - truth[j, 0], j in matched) for j in range(len(truth))]
        detections += len(found)
        correct += len(pairs)
    widths, seen = np.array([w for w, _ in hits]), np.array([s for _, s in hits])
    by_size = {}
    for low, high in ((0, 20), (20, 30), (30, 45), (45, 1000)):
        bucket = (widths >= low) & (widths < high)
        by_size[f"{low}-{high}px"] = {"signs": int(bucket.sum()), "recall": round(float(seen[bucket].mean()), 3)}
    return {"photos": len(test_photos()), "signs": len(hits), "mAP50": round(float(box.map50), 3),
            "mAP50_95": round(float(box.map), 3), "conf_threshold": signs.conf,
            "recall_at_iou0.4": round(float(seen.mean()), 3),
            "precision_at_iou0.4": round(correct / max(1, detections), 3), "recall_by_width": by_size}


def _abstention(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """What happens once the classifier may answer "I don't know"."""
    predicted, confidence = probabilities.argmax(1), probabilities.max(1)
    accepted = (confidence >= MIN_CLASS_CONFIDENCE) & (predicted != BACKGROUND_ID)
    wrong_action = accepted & np.isin(predicted, ACTIONABLE_IDS) & (predicted != labels)
    return {"accuracy": round(float((predicted == labels).mean()), 4),
            "answered": round(float(accepted.mean()), 4),
            "accuracy_when_answered": round(float((predicted == labels)[accepted].mean()), 4),
            "wrong_actionable": int(wrong_action.sum())}


def evaluate_classifier(signs: SignPerception) -> dict:
    """Stage 2 on the official test crops, also shrunk to small sizes."""
    images, rois, labels = gtsrb.load_arrays(gtsrb.read_crops(gtsrb.DEFAULT_ROOT, "Test.csv"))
    model, device = signs._classifier, signs.device
    probabilities = predict_probabilities(model, images, rois, device)
    correct = probabilities.argmax(1) == labels
    recall = [float(correct[labels == c].mean()) for c in range(NUM_SIGN_CLASSES)]
    report = {"crops": len(labels), "threshold": MIN_CLASS_CONFIDENCE, **_abstention(probabilities, labels),
              "balanced_accuracy": round(float(np.mean(recall)), 4),
              "stop_recall": round(recall[STOP_ID], 4), "yield_recall": round(recall[YIELD_ID], 4),
              "speed_limit_recall": round(float(correct[np.isin(labels, list(SPEED_LIMITS_KMH))].mean()), 4),
              "worst_classes": sorted(((round(r, 3), c) for c, r in enumerate(recall)))[:5],
              "at_sign_width": {}}
    for width in (12, 16, 24):
        # The cached 64 px image shows the sign over ~80% of its width.
        side = round(width / 0.8)
        small = np.stack([cv2.resize(cv2.resize(im, (side, side), interpolation=cv2.INTER_AREA),
                                     (gtsrb.CACHE_SIZE, gtsrb.CACHE_SIZE)) for im in images])
        report["at_sign_width"][f"{width}px"] = _abstention(
            predict_probabilities(model, small, rois, device), labels)

    report["background"] = {}
    sources = {"random_test_crops": background_crops("test", 10, seed=1)}
    if HARD_NEGATIVES.exists():
        sources["detector_false_alarms"] = np.load(HARD_NEGATIVES)["test"]
    for name, crops in sources.items():
        p = predict_probabilities(model, crops, full_frame_rois(len(crops)), device)
        named = (p.max(1) >= MIN_CLASS_CONFIDENCE) & (p.argmax(1) != BACKGROUND_ID)
        report["background"][name] = {
            "crops": len(crops), "called_background": round(float((p.argmax(1) == BACKGROUND_ID).mean()), 4),
            "named_as_a_sign": int(named.sum()),
            "named_as_actionable": int((named & np.isin(p.argmax(1), ACTIONABLE_IDS)).sum())}
    return report


def evaluate_end_to_end(signs: SignPerception) -> dict:
    """Both stages on test photos. GTSDB's copy only names four categories."""
    total = found_count = rejected = answered = right = false_alarms = false_actions = 0
    for _, photo, boxes in test_photos():
        truth = np.array([b["bbox"] for b in boxes])
        found, _ = signs.find_boxes(photo)
        probabilities = signs.classify(photo, found)
        ids, confidence = probabilities.argmax(1), probabilities.max(1)
        named = (ids != BACKGROUND_ID) & (confidence >= MIN_CLASS_CONFIDENCE)
        pairs = match(found, truth, 0.4)
        total += len(boxes)
        found_count += len(pairs)
        for i, j in pairs:
            rejected += ids[i] == BACKGROUND_ID
            if named[i]:
                answered += 1
                right += CATEGORY_OF_CLASS[int(ids[i])] == boxes[j]["category"]
        unmatched = sorted(set(range(len(found))) - {i for i, _ in pairs})
        false_alarms += int((ids[unmatched] != BACKGROUND_ID).sum())
        false_actions += int((named[unmatched] & np.isin(ids[unmatched], ACTIONABLE_IDS)).sum())
    return {"signs": total, "detected": found_count, "real_signs_rejected_as_background": int(rejected),
            "named_confidently": answered,
            "right_category_when_named": round(right / max(1, answered), 3),
            "detections_without_a_label": false_alarms, "of_those_actionable": false_actions}


def stop_composites(count: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """640 px wide test photos, each with one unseen real stop sign blended in."""
    rng = random.Random(seed)
    crops = [c for c in gtsrb.read_crops(gtsrb.DEFAULT_ROOT, "Test.csv") if c.class_id == STOP_ID]
    photos = test_photos()
    out = []
    for _ in range(count):
        _, photo, boxes = rng.choice(photos)
        scale = 640 / photo.shape[1]
        image = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        size = rng.randint(15, 60)
        sharp = [c for c in crops if c.roi[2] - c.roi[0] >= size * 0.7]
        truth = np.array([b["bbox"] for b in boxes]) * scale
        for _ in range(50):
            x, y = rng.randint(0, 640 - size), rng.randint(0, int((image.shape[0] - size) * 0.7))
            box = np.array([[x, y, x + size, y + size]], float)
            if iou_matrix(box, truth).max() == 0:
                paste_sign(image, rng.choice(sharp), x, y, size)
                out.append((image, box))
                break
    return out


def compare_stop_signs(signs: SignPerception, stock_weights: str, count: int) -> dict:
    """Stop-sign recall and false alarms: ours against stock COCO YOLO11n."""
    from ultralytics import YOLO

    stock = YOLO(stock_weights)

    def ours(image: np.ndarray) -> np.ndarray:
        return np.array([s.bbox for s in signs.detect(image) if s.kind == "stop"], float).reshape(-1, 4)

    def baseline(image: np.ndarray) -> np.ndarray:
        result = stock.predict(image, imgsz=signs._input_size(image), conf=signs.conf,
                               classes=[COCO_STOP_SIGN], verbose=False)[0]
        return result.boxes.xyxy.cpu().numpy()

    composites = stop_composites(count)
    widths = np.array([box[0, 2] - box[0, 0] for _, box in composites])
    report = {"composites": len(composites)}
    for name, detect in (("ours", ours), ("stock_yolo11n", baseline)):
        hit = np.array([bool(match(detect(image), box, 0.4)) for image, box in composites])
        report[name] = {"recall": round(float(hit.mean()), 3),
                        "recall_15_30px": round(float(hit[widths < 30].mean()), 3),
                        "recall_30_60px": round(float(hit[widths >= 30].mean()), 3),
                        "photos_with_a_stop_answer": [n for n, photo, _ in test_photos() if len(detect(photo))]}
    return report


def evaluate_lights() -> dict:
    """classify_light_state on hand-labelled boxes found by stock YOLO11n.

    "unknown" labels are switched-off or sideways lights and things that are
    not lights at all. The rules were tuned on the "tuning" boxes; the
    brightness bar for yellow was added after also seeing the held-out errors,
    so the held-out false-colour count is slightly optimistic.
    """
    boxes = json.loads(LIGHT_LABELS.read_text())["boxes"]
    report = {}
    for name in ("tuning", "held_out"):
        counts = {"lit": 0, "lit_right": 0, "lit_wrong_colour": 0, "lit_unknown": 0,
                  "unlit_or_other": 0, "false_colour": 0}
        for entry in (b for b in boxes if b["set"] == name):
            state, _ = classify_light_state(cv2.imread(str(Path("datasets") / entry["image"])), entry["bbox"])
            if entry["state"] == "unknown":
                counts["unlit_or_other"] += 1
                counts["false_colour"] += state != "unknown"
            else:
                counts["lit"] += 1
                outcome = {"unknown": "lit_unknown", entry["state"]: "lit_right"}.get(state, "lit_wrong_colour")
                counts[outcome] += 1
        report[name] = counts
    return report


def measure_speed(signs: SignPerception, repeats: int = 30) -> dict:
    """Median and best wall time per frame. The best is least disturbed by other jobs."""
    photo = test_photos()[0][1]
    report = {}
    for width, height in ((640, 480), (1280, 720)):
        frame = cv2.resize(photo, (width, height))
        signs.detect(frame)                         # the first call includes warm-up
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            signs.detect(frame)
            times.append((time.perf_counter() - start) * 1000)
        report[f"{width}x{height}"] = {"median_ms": round(float(np.median(times)), 1),
                                       "best_ms": round(min(times), 1)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", default="weights/sign_detector.pt")
    parser.add_argument("--classifier", default="weights/sign_classifier.pt")
    parser.add_argument("--stock", default="datasets/pretrained/yolo11n.pt")
    parser.add_argument("--composites", type=int, default=200)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("reports/signs.json"))
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    signs = SignPerception(args.detector, args.classifier, device="cpu")
    report = {}
    for name, run in (("classifier", lambda: evaluate_classifier(signs)),
                      ("detector", lambda: evaluate_detector(signs, args.detector)),
                      ("end_to_end", lambda: evaluate_end_to_end(signs)),
                      ("stop_signs", lambda: compare_stop_signs(signs, args.stock, args.composites)),
                      ("traffic_lights", evaluate_lights),
                      ("speed", lambda: {"threads": args.threads, **measure_speed(signs)})):
        report[name] = run()
        _logger.info("%s: %s", name, json.dumps(report[name]))
        args.output.parent.mkdir(exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
