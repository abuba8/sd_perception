"""Build the detector's training set from four sources of real photographs.

=========  ======================================  ===========================
Source     Boxes                                   What it teaches
=========  ======================================  ===========================
KITTI      human; traffic lights from the teacher  accurate boxes, cyclists
comma10k   teacher only                            lights, night, US roads,
                                                   the camera our game imitates
VOC2007    human; traffic lights from the teacher  large, close objects
coco128    human (one half; other half is a test)  the same
=========  ======================================  ===========================

Three ideas shape the code:

*Same scale as at run time.* How many pixels a car at 20 m covers depends on the
focal length in pixels, f. The game and the shrunk comma10k have f ~ 500. KITTI
has f = 721 at 1242 px, so its frames are shrunk by 500/721 to match.

*No wasted pixels.* KITTI frames are wide strips. Letterboxed into 640x640 they
would be two-thirds grey padding, paid for in every forward pass. Two 640x240
crops from different frames, stacked, fill a 640x480 tile exactly.

*Ignore regions.* The YOLO loss calls everything unlabelled background. Where we
are not sure (teacher half convinced, KITTI "misc", distant cars KITTI left
unlabelled) that would be teaching a falsehood, so those pixels are painted
grey: the network can neither learn from them nor be punished for them.

    python -m training.data.detector_mix
"""

from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from perception.detector import DETECTOR_CLASSES, build_class_map
from perception.types import CLASS_TRAFFIC_LIGHT, CLASS_TRUCK
from training.data.kitti import DATASETS, LabelledFrame, load_frame, split_ids
from training.data.voc import road_user_images
from training.detector_teacher import merge_riders, teacher_cache

OUT_ROOT = DATASETS / "road_users"
TILE_W, TILE_H = 640, 480
KITTI_SCALE = 500.0 / 721.0
GREY = 114                     # the padding value YOLO models are trained with
MIN_BOX_PX = 4                 # smaller boxes are noise at stride 8

# Teacher confidence: above LABEL it is a label, between the two we ignore.
LABEL_CONF = 0.40
IGNORE_CONF = 0.20
# Small distant lights get low scores from the teacher but are usually real, and
# the car must see them early. Label and ignore them at lower confidence.
LIGHT_LABEL_CONF = 0.30
LIGHT_IGNORE_CONF = 0.10
# COCO's "truck" includes pickups and many SUVs, ours means "big vehicle" (the
# distance estimate relies on it). On comma10k crops, only above ~0.85 is a
# teacher truck nearly always a lorry or a bus.
TRUCK_LABEL_CONF = 0.85
# Classes the teacher may add to KITTI. KITTI has no lights, and files buses
# under "misc" at best. It does label cars and people, so there we trust it.
LIGHT = DETECTOR_CLASSES.index(CLASS_TRAFFIC_LIGHT)
TRUCK = DETECTOR_CLASSES.index(CLASS_TRUCK)
KITTI_TEACHER_CLASSES = [LIGHT, TRUCK]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union of (N, 4) and (M, 4) boxes."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def without_duplicates(rows: np.ndarray) -> np.ndarray:
    """Keep one box per object where the teacher drew two, such as car + truck.

    Greedy non-maximum suppression across classes. Trucks go last, so when the
    teacher wavers between car and truck, car wins (see TRUCK_LABEL_CONF).
    """
    order = np.lexsort((-rows[:, 4], rows[:, 5] == TRUCK))
    overlap = box_iou(rows[:, :4], rows[:, :4])
    kept: list[int] = []
    for index in order:
        if not (overlap[index, kept] > 0.6).any():
            kept.append(index)
    return rows[kept]


def add_teacher(frame: LabelledFrame, rows: np.ndarray,
                may_label: list[int]) -> LabelledFrame:
    """Merge teacher detections into a frame's (possibly empty) human labels.

    Boxes that match a human label are dropped: humans win. The rest become
    labels if confident and of a class in ``may_label``, else ignore regions.
    """
    floor = np.where(rows[:, 5] == LIGHT, LIGHT_IGNORE_CONF, IGNORE_CONF)
    rows = without_duplicates(rows[rows[:, 4] >= floor])
    boxes, classes, scores = merge_riders(rows[:, :4], rows[:, 5].astype(int), rows[:, 4])
    if len(frame.boxes) and len(boxes):
        new = box_iou(boxes, frame.boxes).max(axis=1) < 0.4
        boxes, classes, scores = boxes[new], classes[new], scores[new]
    needed = np.full(len(classes), LABEL_CONF)
    needed[classes == TRUCK] = TRUCK_LABEL_CONF
    needed[classes == LIGHT] = LIGHT_LABEL_CONF
    is_label = (scores >= needed) & np.isin(classes, may_label)
    return replace(
        frame,
        boxes=np.concatenate([frame.boxes, boxes[is_label]]),
        classes=np.concatenate([frame.classes, classes[is_label]]),
        ignore=np.concatenate([frame.ignore, boxes[~is_label]]))


def paint_ignored(image: np.ndarray, frame: LabelledFrame) -> np.ndarray:
    """Grey out ignore regions, but never pixels that belong to a label."""
    painted = image.copy()
    for x1, y1, x2, y2 in frame.ignore.round().astype(int).clip(0):
        painted[y1:y2, x1:x2] = GREY
    for x1, y1, x2, y2 in frame.boxes.round().astype(int).clip(0):
        painted[y1:y2, x1:x2] = image[y1:y2, x1:x2]
    return painted


def crop(image: np.ndarray, boxes: np.ndarray, classes: np.ndarray, scale: float,
         x0: int, y0: int, width: int, height: int,
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale an image, cut a window, and carry the boxes along.

    A box is kept if at least 40 % of it is inside the window; a sliver of a
    bumper at the edge is not a fair example of a car.
    """
    scaled = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    window = np.full((height, width, 3), GREY, np.uint8)
    part = scaled[y0:y0 + height, x0:x0 + width]
    window[:part.shape[0], :part.shape[1]] = part

    moved = boxes * scale - (x0, y0, x0, y0)
    clipped = moved.clip(0, (width, height, width, height))
    area = (moved[:, 2:] - moved[:, :2]).prod(axis=1)
    size = clipped[:, 2:] - clipped[:, :2]
    keep = (size.prod(axis=1) > 0.4 * area) & (size.min(axis=1) >= MIN_BOX_PX)
    return window, clipped[keep], classes[keep]


def kitti_strip(frame: LabelledFrame, rng: random.Random,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A random 640x240 window of a KITTI frame at run-time scale."""
    image = paint_ignored(cv2.imread(str(frame.path)), frame)
    width, height = (int(v * KITTI_SCALE) for v in frame.size)
    x0 = rng.randint(0, max(0, width - TILE_W))
    y0 = rng.randint(0, max(0, height - TILE_H // 2))
    return crop(image, frame.boxes, frame.classes, KITTI_SCALE, x0, y0, TILE_W, TILE_H // 2)


def fit_tile(frame: LabelledFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shrink or enlarge a whole photo to fit one tile, keeping its shape."""
    scale = min(TILE_W / frame.size[0], TILE_H / frame.size[1])
    image = paint_ignored(cv2.imread(str(frame.path)), frame)
    return crop(image, frame.boxes, frame.classes, scale,
                0, 0, TILE_W, TILE_H)


def write_sample(split: str, name: str, image: np.ndarray, boxes: np.ndarray,
                 classes: np.ndarray) -> None:
    """Store one image and its label file in YOLO format."""
    height, width = image.shape[:2]
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2 / (width, height)
    size = (boxes[:, 2:] - boxes[:, :2]) / (width, height)
    lines = [f"{c} {x:.5f} {y:.5f} {w:.5f} {h:.5f}"
             for c, (x, y), (w, h) in zip(classes, centre, size)]
    cv2.imwrite(str(OUT_ROOT / "images" / split / f"{name}.jpg"), image,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    (OUT_ROOT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def coco128_frames(split: str) -> list[LabelledFrame]:
    """coco128 with our classes. Even positions train, odd ones are held out."""
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    class_map = build_class_map(YAML.load(check_yaml("coco128.yaml"))["names"])
    root = DATASETS / "coco128" / "coco128"
    frames = []
    for path in sorted((root / "images" / "train2017").glob("*.jpg"))[split == "val"::2]:
        height, width = cv2.imread(str(path)).shape[:2]
        label = root / "labels" / "train2017" / f"{path.stem}.txt"
        text = label.read_text() if label.exists() else ""
        rows = np.array([r.split() for r in text.splitlines()], float).reshape(-1, 5)
        rows = rows[[int(c) in class_map for c in rows[:, 0]]]
        half = rows[:, 3:5] * (width, height) / 2
        centre = rows[:, 1:3] * (width, height)
        boxes = np.concatenate([centre - half, centre + half], axis=1)
        classes = np.array([class_map[int(c)] for c in rows[:, 0]], dtype=int)
        boxes, classes, _ = merge_riders(boxes, classes, np.ones(len(boxes)))
        frames.append(LabelledFrame(path, (width, height), boxes, classes, np.empty((0, 4))))
    return frames


def comma_frames(name: str) -> list[LabelledFrame]:
    """comma10k images labelled by the teacher alone."""
    everything = list(range(len(DETECTOR_CLASSES)))
    blank = LabelledFrame(Path(), (TILE_W, TILE_H), np.empty((0, 4)),
                          np.empty(0, dtype=int), np.empty((0, 4)))
    return [add_teacher(replace(blank, path=DATASETS / image), rows, everything)
            for image, rows in teacher_cache(name).items()]


def kitti_train_frames() -> list[LabelledFrame]:
    """Those KITTI training frames that the teacher has seen."""
    rows = {Path(image).stem: r for image, r in teacher_cache("kitti").items()}
    return [add_teacher(load_frame(i), rows[i], KITTI_TEACHER_CLASSES)
            for i in split_ids("train") if i in rows]


def build(kitti_passes: int, coco_copies: int, seed: int) -> None:
    """Write the training tiles, their labels and road_users.yaml."""
    rng = random.Random(seed)
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (OUT_ROOT / kind / split).mkdir(parents=True)

    totals: dict[str, np.ndarray] = {}

    def add(source: str, name: str, image: np.ndarray, boxes: np.ndarray,
            classes: np.ndarray) -> None:
        write_sample("train", f"{source}_{name}", image, boxes, classes)
        counts = np.bincount(classes, minlength=len(DETECTOR_CLASSES))
        totals[source] = totals.get(source, 0) + np.append(counts, 1)

    kitti = kitti_train_frames()
    for number in range(kitti_passes):
        rng.shuffle(kitti)
        for top, bottom in zip(kitti[::2], kitti[1::2]):
            image_a, boxes_a, classes_a = kitti_strip(top, rng)
            image_b, boxes_b, classes_b = kitti_strip(bottom, rng)
            add("kitti", f"{number}_{top.path.stem}_{bottom.path.stem}",
                np.vstack([image_a, image_b]),
                np.concatenate([boxes_a, boxes_b + (0, TILE_H // 2, 0, TILE_H // 2)]),
                np.concatenate([classes_a, classes_b]))

    for frame in comma_frames("comma"):
        add("comma", frame.path.stem, paint_ignored(cv2.imread(str(frame.path)), frame),
            frame.boxes, frame.classes)

    voc_rows = {Path(image).stem: r for image, r in teacher_cache("voc").items()}
    for frame in road_user_images("train", len(voc_rows)):
        add("voc", frame.path.stem,
            *fit_tile(add_teacher(frame, voc_rows[frame.path.stem], [LIGHT])))
    for frame in coco128_frames("train"):
        sample = fit_tile(frame)
        for copy in range(coco_copies):
            add("coco", f"{copy}_{frame.path.stem}", *sample)
    for frame in coco128_frames("val"):
        write_sample("val", f"coco_{frame.path.stem}", *fit_tile(frame))

    for source, counts in totals.items():
        print(f"{source:6s} {counts[-1]:5d} tiles",
              dict(zip(DETECTOR_CLASSES, counts[:-1].tolist())))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(DETECTOR_CLASSES))
    # Ultralytics insists on scoring a val set once, after the last epoch. These
    # few images satisfy it; the real test is training/eval_detector.py.
    (OUT_ROOT / "road_users.yaml").write_text(
        f"path: {OUT_ROOT.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kitti-passes", type=int, default=2,
                        help="how often each KITTI frame is used, with new crops")
    parser.add_argument("--coco-copies", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.kitti_passes, args.coco_copies, args.seed)


if __name__ == "__main__":
    main()
