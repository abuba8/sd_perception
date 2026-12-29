"""Pseudo-label real driving images with a stronger, COCO-trained teacher.

KITTI does not label traffic lights. A network fine-tuned on it is told, frame
after frame, that every light is background, and forgets the class
("catastrophic forgetting"). The cure is to supply the missing labels: YOLO11s
(9.4 M parameters, 3.6x our student, run at twice its resolution) marks lights
in KITTI and VOC, and all road users in comma10k, a set of real dash-cam images without
any boxes. With a GPU, use ``--teacher datasets/pretrained/yolo11x.pt``.

Raw teacher output is stored at a low threshold; what counts as a label is
decided later, in training/data/detector_mix.py, so thresholds can change
without rerunning the slow part. Runs can be interrupted and resumed.

    python -m training.detector_teacher            # ~40 min on one free CPU core
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from perception.detector import DETECTOR_CLASSES, build_class_map
from perception.types import CLASS_CYCLIST, CLASS_PEDESTRIAN
from perception.utils import get_device, get_logger
from training.data.kitti import DATASETS, KITTI_ROOT, split_ids

_logger = get_logger(__name__)

TEACHER_WEIGHTS = DATASETS / "pretrained" / "yolo11s.pt"
CACHE_ROOT = DATASETS / "detector_teacher"
PEDESTRIAN = DETECTOR_CLASSES.index(CLASS_PEDESTRIAN)
CYCLIST = DETECTOR_CLASSES.index(CLASS_CYCLIST)


def cpu_has_bf16(device: str) -> bool:
    """True if we run on a CPU with bfloat16 instructions (AVX512-bf16, AMX).

    Elsewhere bfloat16 is emulated, which is slower than plain float32.
    """
    return (device == "cpu" and torch.backends.mkldnn.is_available()
            and torch.ops.mkldnn._is_mkldnn_bf16_supported())


def merge_riders(boxes: np.ndarray, classes: np.ndarray, scores: np.ndarray,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn COCO's person + bicycle pairs into KITTI-style cyclist boxes.

    COCO boxes the bicycle and the rider separately; KITTI draws one box round
    both. A two-wheeler (already mapped to our cyclist id) absorbs the person
    standing over it: the one who shares most of their width with it and
    overlaps it vertically. A two-wheeler without a rider is dropped, because a
    parked bicycle is not a road user.
    """
    keep = classes != CYCLIST
    out_boxes, out_scores = [], []
    for bike in np.flatnonzero(~keep):
        best, best_share = None, 0.0
        for person in np.flatnonzero(keep & (classes == PEDESTRIAN)):
            top_left = np.maximum(boxes[bike, :2], boxes[person, :2])
            overlap = np.minimum(boxes[bike, 2:], boxes[person, 2:]) - top_left
            size = boxes[person, 2:] - boxes[person, :2]
            share_w, share_h = overlap / np.maximum(size, 1e-6)
            if share_w > 0.5 and share_h > 0.2 and share_w * share_h > best_share:
                best, best_share = person, share_w * share_h
        if best is not None:
            keep[best] = False
            out_boxes.append(np.concatenate([
                np.minimum(boxes[bike, :2], boxes[best, :2]),
                np.maximum(boxes[bike, 2:], boxes[best, 2:])]))
            out_scores.append(max(scores[bike], scores[best]))
    n = len(out_boxes)
    return (np.concatenate([boxes[keep], np.array(out_boxes).reshape(n, 4)]),
            np.concatenate([classes[keep], np.full(n, CYCLIST, dtype=int)]),
            np.concatenate([scores[keep], np.array(out_scores)]))


def teacher_cache(name: str) -> dict[str, np.ndarray]:
    """Load cached teacher rows: path -> (N, 6) of x1 y1 x2 y2 score class."""
    path = CACHE_ROOT / f"{name}.jsonl"
    if not path.exists():
        return {}
    records = (json.loads(line) for line in path.read_text().splitlines())
    return {r["image"]: np.array(r["rows"], dtype=float).reshape(-1, 6) for r in records}


def label_images(name: str, images: list[Path], imgsz: int, conf: float,
                 device: str, teacher: str, threads: int) -> None:
    """Run the teacher over ``images``, appending to the cache called ``name``."""
    from ultralytics import YOLO

    done = teacher_cache(name)
    todo = [p for p in images if str(p.relative_to(DATASETS)) not in done]
    _logger.info("%s: %d cached, %d to label", name, len(images) - len(todo), len(todo))
    if not todo:
        return
    model = YOLO(teacher)
    class_map = build_class_map(model.names)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    # bfloat16 makes the teacher ~3x faster on CPUs that support it.
    use_bf16 = cpu_has_bf16(device)
    with (CACHE_ROOT / f"{name}.jsonl").open("a") as out:
        for index, path in enumerate(todo):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                boxes = model.predict(str(path), imgsz=imgsz, conf=conf, iou=0.6,
                                      classes=list(class_map), device=device,
                                      verbose=False)[0].boxes
            # Ultralytics claims every core when it sets up its predictor.
            torch.set_num_threads(threads)
            rows = [[*(round(v, 1) for v in xyxy), round(score, 3), class_map[int(c)]]
                    for xyxy, score, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(),
                                              boxes.cls.tolist())]
            out.write(json.dumps({"image": str(path.relative_to(DATASETS)),
                                  "rows": rows}) + "\n")
            out.flush()
            if index % 100 == 99:
                _logger.info("%s: %d/%d", name, index + 1, len(todo))


def comma10k_images(split: str, count: int) -> list[Path]:
    """The first ``count`` images of our local 640x480 comma10k copy.

    training/data/comma10k.py made the copy, shuffled it, and made sure that no
    drive appears in both of its splits.
    """
    root = DATASETS / "comma10k_640"
    names = (root / f"{split}.txt").read_text().split()[:count]
    return [root / "images" / f"{Path(name).stem}.jpg" for name in names]


def spread(items: list, count: int) -> list:
    """``count`` items evenly spaced over the list, so every drive is sampled."""
    if count >= len(items):
        return items
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", default=str(TEACHER_WEIGHTS))
    parser.add_argument("--kitti", type=int, default=1400, help="KITTI train frames")
    parser.add_argument("--comma", type=int, default=2000, help="comma10k train images")
    parser.add_argument("--comma-val", type=int, default=400, help="comma10k val images")
    parser.add_argument("--voc", type=int, default=1000, help="VOC2007 train images")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = get_device(args.device)

    index = {p.stem: p for p in (KITTI_ROOT / "images").glob("*/*.png")}
    label_images("kitti", [index[i] for i in spread(split_ids("train"), args.kitti)],
                 imgsz=1248, conf=args.conf, device=device,
                 teacher=args.teacher, threads=args.threads)
    label_images("comma_val", comma10k_images("val", args.comma_val),
                 imgsz=832, conf=args.conf, device=device,
                 teacher=args.teacher, threads=args.threads)
    label_images("comma", comma10k_images("train", args.comma),
                 imgsz=832, conf=args.conf, device=device,
                 teacher=args.teacher, threads=args.threads)
    # VOC boxes people and vehicles but no lights, like KITTI.
    from training.data.voc import road_user_images   # imports merge_riders from here
    label_images("voc", [f.path for f in road_user_images("train", args.voc)],
                 imgsz=640, conf=args.conf, device=device,
                 teacher=args.teacher, threads=args.threads)


if __name__ == "__main__":
    main()
