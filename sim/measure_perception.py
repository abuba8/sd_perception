"""How well do networks trained on real photographs understand the game?

Two steps, so that Chrome and the networks never need memory at the same time:

    python -m sim.measure_perception capture            # drive, save frames + truth
    python -m sim.measure_perception score              # run the networks on them

``capture`` steers with ground truth (``follow_lane``), because here the car
only has to visit the places; the real driving stack is tested by
scripts/evaluate_driving.py. Nothing captured here may be used for training.
``score`` writes reports/sim.json and picture sheets to outputs/sim_truth/.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from perception.types import SEG_CLASS_NAMES, SEG_LANE, SEG_MOVABLE, SEG_ROAD, ControlCommand
from sim.bridge import SCENARIOS, SimBridge

DATA = Path("outputs/sim_truth")
BINS_M = (0, 10, 20, 30, 40, 60, 100)
# An object counts only if most of it is visible and it is more than a speck.
MIN_VISIBLE, MIN_HEIGHT_PX = 0.6, 8
MATCH_IOU = 0.4
# KITTI has no buses or ambulances of these kinds: accept either vehicle class.
ACCEPTED = {"car": {"car", "truck"}, "truck": {"car", "truck"}, "pedestrian": {"pedestrian"},
            "cyclist": {"cyclist", "pedestrian"}, "traffic_light": {"traffic_light"}}


def follow_lane(gt: dict, speed: float, target_speed: float) -> ControlCommand:
    """Drive on ground truth: feed-forward curvature plus feedback on the errors."""
    calm = min(1.0, 8.0 / max(speed, 4.0))
    curvature = (gt["curvature"] - calm * (0.04 * gt["lateral_offset_m"] + 0.25 * gt["heading_error_rad"]))
    steer = math.atan(2.7 * curvature) / 0.5
    lead = gt["lead_distance_m"]
    if lead is not None:
        target_speed = min(target_speed, max(0.0, (lead - 6.0) / 1.5))
    error = target_speed - speed
    return ControlCommand(steer=float(np.clip(steer, -1, 1)), throttle=float(np.clip(0.4 * error, 0, 1)),
                          brake=float(np.clip(-0.2 * error, 0, 1)))


def capture(scenarios: list[str], every_m: float, seed: int, speed: float) -> None:
    """Drive each route once and save a frame with its truth every few metres."""
    DATA.mkdir(parents=True, exist_ok=True)
    with SimBridge(port=0, scenario=scenarios[0], dt=0.2, seed=seed, timeout_s=180) as sim:
        for name in scenarios:
            obs, due, count = sim.reset(name), 0.0, 0
            for _ in range(5000):
                if obs.gt["route_progress_m"] >= due:
                    truth = sim.truth()
                    stem = DATA / f"{name}_{count:03d}"
                    cv2.imwrite(f"{stem}.png", obs.frame_bgr)
                    cv2.imwrite(f"{stem}_mask.png", truth.mask)
                    Path(f"{stem}.json").write_text(json.dumps({"gt": obs.gt, "objects": truth.objects}))
                    due, count = due + every_m, count + 1
                if obs.done:
                    break
                obs = sim.step(follow_lane(obs.gt, obs.ego.speed_mps, speed))
            print(f"{name}: {count} frames, reached {obs.gt['route_progress_m']:.0f} m, "
                  f"collision={obs.gt['collision']}", flush=True)


def box_iou(a: list[float], b: list[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def is_fair(obj: dict) -> bool:
    """Is enough of the object in the picture to expect a detection?"""
    if "bbox" not in obj or obj["bbox"][3] - obj["bbox"][1] < MIN_HEIGHT_PX:
        return False
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return area(obj["bbox"]) >= MIN_VISIBLE * area(obj["full_bbox"])


class Recall:
    """Counts found / present per class and distance range."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    def add(self, name: str, distance: float, found: bool) -> None:
        for low, high in zip(BINS_M, BINS_M[1:], strict=False):
            if low <= distance < high:
                cell = self.counts[name][f"{low}-{high} m"]
                cell[0] += int(found)
                cell[1] += 1

    def table(self) -> dict:
        order = [f"{a}-{b} m" for a, b in zip(BINS_M, BINS_M[1:], strict=False)]
        return {name: {k: {"found": bins[k][0], "present": bins[k][1]} for k in order if k in bins}
                for name, bins in self.counts.items()}


def score(limit: int | None) -> dict:
    """Run every network whose weights exist on the captured frames."""
    import torch

    from perception.detector import RoadUserDetector
    from perception.segmentation import SegmentationModel
    from perception.signs import SignPerception, classify_light_state

    torch.set_num_threads(1)
    frames = sorted(p for p in DATA.glob("*.png") if not p.stem.endswith("_mask"))[:limit]
    if not frames:
        raise SystemExit("No frames. Run `python -m sim.measure_perception capture` first.")
    have = lambda name: Path(f"weights/{name}.pt").exists()  # noqa: E731
    segmenter = SegmentationModel() if have("segmentation") else None
    detector = RoadUserDetector() if have("detector") else None
    signs = SignPerception() if have("sign_detector") and have("sign_classifier") else None

    confusion: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((5, 5), np.int64))
    recall, sign_reading, light_states = Recall(), [0, 0], [0, 0]
    false_alarms: dict[str, int] = defaultdict(int)
    tiles: dict[str, list[np.ndarray]] = defaultdict(list)

    for path in frames:
        scenario = path.stem.rsplit("_", 1)[0]
        frame = cv2.imread(str(path))
        truth = cv2.imread(str(path.with_name(path.stem + "_mask.png")), cv2.IMREAD_GRAYSCALE)
        meta = json.loads(path.with_suffix(".json").read_text())
        drawing = frame.copy()

        if segmenter:
            predicted = segmenter.predict(frame).class_map
            confusion[scenario] += np.bincount(
                truth.ravel().astype(int) * 5 + predicted.ravel(), minlength=25).reshape(5, 5)
            for cls, colour in ((SEG_ROAD, (150, 90, 0)), (SEG_LANE, (0, 0, 255)), (SEG_MOVABLE, (0, 220, 0))):
                where = predicted == cls
                drawing[where] = (0.55 * drawing[where] + 0.45 * np.array(colour)).astype(np.uint8)

        found = [(d.class_name, d.bbox, d.confidence) for d in detector.detect(frame)] if detector else []
        read = signs.detect(frame) if signs else []
        used: set[int] = set()
        for obj in filter(lambda o: "bbox" in o, meta["objects"]):
            fair = is_fair(obj)
            if obj["class"] == "sign":
                hit = next((s for s in read if box_iou(s.bbox, obj["bbox"]) >= MATCH_IOU), None)
                if signs and fair:
                    recall.add("sign", obj["distance_m"], hit is not None)
                    if hit:
                        right = hit.kind == obj["kind"] and hit.speed_limit_kmh == obj["kmh"]
                        sign_reading[0] += int(right)
                        sign_reading[1] += 1
                continue
            hits = [i for i, (name, box, _) in enumerate(found)
                    if name in ACCEPTED[obj["class"]] and box_iou(box, obj["bbox"]) >= MATCH_IOU]
            used.update(hits)
            if detector and fair:
                recall.add(obj["class"], obj["distance_m"], bool(hits))
                if hits and obj["class"] == "traffic_light":
                    state, _ = classify_light_state(frame, found[hits[0]][1])
                    light_states[0] += int(state == obj["state"])
                    light_states[1] += 1
        for i, (name, box, confidence) in enumerate(found):
            on_object = any("bbox" in o and box_iou(box, o["bbox"]) > 0.1 for o in meta["objects"])
            false_alarms[name] += int(i not in used and not on_object)
            _draw(drawing, box, f"{name} {confidence:.2f}", (0, 255, 255))
        for sign in read:
            _draw(drawing, sign.bbox, f"{sign.kind} {sign.speed_limit_kmh or ''}", (255, 0, 255))
        tiles[scenario].append(drawing)

    for scenario, images in tiles.items():
        _sheet(images, DATA / f"sheet_{scenario}.jpg")
    result = {
        "frames": {name: len(images) for name, images in tiles.items()},
        "segmentation_iou": {name: _iou(c) for name, c in {**confusion, "all": sum(confusion.values())}.items()}
        if segmenter else None,
        "detection_recall": recall.table(),
        "false_alarms": dict(false_alarms),
        "sign_reading": {"correct": sign_reading[0], "detected": sign_reading[1]},
        "light_state": {"correct": light_states[0], "detected": light_states[1]},
    }
    Path("reports/sim.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return result


def _iou(confusion: np.ndarray) -> dict[str, float]:
    """Intersection over union per class; rows = truth, columns = prediction."""
    inter = np.diag(confusion)
    union = confusion.sum(0) + confusion.sum(1) - inter
    return {name: round(float(inter[i] / union[i]), 3)
            for i, name in enumerate(SEG_CLASS_NAMES) if confusion[i].sum() > 0}


def _draw(image: np.ndarray, box: tuple, text: str, colour: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, 1)
    cv2.putText(image, text, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)


def _sheet(images: list[np.ndarray], path: Path, count: int = 12, columns: int = 4) -> None:
    """Contact sheet of evenly spaced frames, for a human to look at."""
    picks = [images[i] for i in np.linspace(0, len(images) - 1, min(count, len(images))).astype(int)]
    while len(picks) % columns:
        picks.append(np.zeros_like(picks[0]))
    rows = [np.hstack(picks[i:i + columns]) for i in range(0, len(picks), columns)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=("capture", "score"))
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument("--every", type=float, default=15.0, help="metres between saved frames")
    parser.add_argument("--speed", type=float, default=10.0, help="driving speed, m/s")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="score only this many frames")
    args = parser.parse_args()
    if args.action == "capture":
        capture(args.scenarios, args.every, args.seed, args.speed)
    else:
        score(args.limit)


if __name__ == "__main__":
    main()
