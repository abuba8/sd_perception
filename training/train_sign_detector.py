"""Fine-tune YOLO11n to find traffic signs (one class) on GTSDB.

Default commands (CPU, one thread; see reports/signs.md for wall times):
    python -m training.data.gtsdb                            # restore photos
    python -m training.train_sign_detector --make-tiles      # cut training tiles
    python -m training.train_sign_detector --epochs 6
    python -m training.train_sign_detector --mine-negatives  # for the classifier
Longer, on a GPU:
    python -m training.train_sign_detector --make-tiles --tiles-per-photo 12
    python -m training.train_sign_detector --epochs 60 --batch 32 --device auto

Why tiles? Half of the signs are under 30 px wide in an 832 px photo. YOLO
training scales whole photos to a fixed square, which would shrink them
further. We cut 416x416 windows at a random zoom instead: signs keep their
pixels and each step is ~2.5x cheaper than a whole photo.

Why paste signs? GTSDB has 884 training signs but only a handful of stop signs,
the one sign that matters most to the car. We cut signs out of the GTSRB
*training* crops with a mask of the sign's shape and blend them into the tiles.
Both parts are real photographs; only the combination is synthetic.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from perception.models.signnet import BACKGROUND_ID, SPEED_LIMITS_KMH, STOP_ID, YIELD_ID, SignNet
from perception.utils import get_device, get_logger
from training.data import gtsdb, gtsrb

_logger = get_logger(__name__)

TILE = 416
TILE_ROOT = Path("datasets/sign_tiles")
MIN_VISIBLE = 0.6        # a sign cut below this fraction by a tile edge is not labelled
# The copy's boxes were drawn by hand and are ~20-25% wider than the sign, by a
# varying amount. Training labels are tightened so that they agree better with
# the exact boxes of pasted signs (box height feeds the distance estimate).
# Validation and test labels are left as they came.
LABEL_SHRINK = 0.88
IMPORTANT_IDS = (STOP_ID, YIELD_ID, *SPEED_LIMITS_KMH)
TRIANGLE_IDS = (11, *range(18, 32))
PRIORITY_ROAD_ID = 12


def sign_outline(class_id: int) -> np.ndarray:
    """Polygon of the sign's shape in unit coordinates of its tight box."""
    if class_id == STOP_ID:
        angles = np.radians(np.arange(22.5, 360, 45))
        return 0.5 + 0.5 * np.stack([np.cos(angles), np.sin(angles)], 1) / math.cos(math.radians(22.5))
    if class_id == YIELD_ID:
        return np.array([[0, 0], [1, 0], [0.5, 1.0]])
    if class_id == PRIORITY_ROAD_ID:
        return np.array([[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]])
    if class_id in TRIANGLE_IDS:
        return np.array([[0.5, 0], [1, 1], [0, 1.0]])
    angles = np.radians(np.arange(0, 360, 10))
    return 0.5 + 0.5 * np.stack([np.cos(angles), np.sin(angles)], 1)


def paste_sign(tile: np.ndarray, crop: gtsrb.SignCrop, x: int, y: int, size: int) -> None:
    """Blend the sign of ``crop`` into ``tile`` (in place) as a size x size patch."""
    x1, y1, x2, y2 = crop.roi
    sign = cv2.imread(str(crop.path))[y1:y2, x1:x2]
    shrink = sign.shape[0] > size
    sign = cv2.resize(sign, (size, size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    # Draw the mask 8x larger and shrink it: that gives soft, anti-aliased edges.
    mask = np.zeros((size * 8, size * 8), np.uint8)
    outline = 0.5 + (sign_outline(crop.class_id) - 0.5) * 0.98
    cv2.fillPoly(mask, [np.round(outline * size * 8).astype(np.int32)], 255)
    alpha = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)[..., None] / 255.0
    region = tile[y:y + size, x:x + size]
    region[:] = (alpha * sign + (1 - alpha) * region).round().astype(np.uint8)


def shrink_box(box: list[float], factor: float) -> list[float]:
    """Scale a box about its own centre."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * (1 - factor) / 2, (y2 - y1) * (1 - factor) / 2
    return [x1 + dx, y1 + dy, x2 - dx, y2 - dy]


def _free_spot(boxes: list[list[float]], size: int, rng: random.Random) -> tuple[int, int] | None:
    """Find a place for a pasted sign that touches no existing sign."""
    for _ in range(20):
        # Signs live in the upper three quarters of a driving photo.
        x, y = rng.randint(0, TILE - size), rng.randint(0, int((TILE - size) * 0.75))
        if all(x > b[2] or x + size < b[0] or y > b[3] or y + size < b[1] for b in boxes):
            return x, y
    return None


def cut_tile(photo: np.ndarray, boxes: list[list[float]], rng: random.Random
             ) -> tuple[np.ndarray, list[list[float]]]:
    """Cut a TILE x TILE window at a random zoom, usually around a sign."""
    zoom = math.exp(rng.uniform(math.log(0.6), math.log(1.6)))
    height, width = photo.shape[:2]
    window = TILE / zoom                     # side of the window in photo pixels
    if boxes and rng.random() < 0.85:
        x1, y1, x2, y2 = rng.choice(boxes)
        left = (x1 + x2) / 2 - rng.uniform(0.1, 0.9) * window
        top = (y1 + y2) / 2 - rng.uniform(0.1, 0.9) * window
    else:
        left, top = rng.uniform(0, width - window), rng.uniform(0, height - window)
    left, top = min(max(left, 0), width - window), min(max(top, 0), height - window)

    transform = np.array([[zoom, 0, -left * zoom], [0, zoom, -top * zoom]])
    tile = cv2.warpAffine(photo, transform, (TILE, TILE), flags=cv2.INTER_LINEAR,
                          borderValue=(gtsdb.FILL_VALUE,) * 3)
    kept = []
    for x1, y1, x2, y2 in boxes:
        moved = np.array([x1 - left, y1 - top, x2 - left, y2 - top]) * zoom
        clipped = moved.clip(0, TILE)
        area = (moved[2] - moved[0]) * (moved[3] - moved[1])
        visible = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
        if visible >= MIN_VISIBLE * area:
            kept.append(clipped.tolist())
        elif visible > 0:                    # neither a clean sign nor background
            a = clipped.astype(int)
            tile[a[1]:a[3] + 1, a[0]:a[2] + 1] = gtsdb.FILL_VALUE
    return tile, kept


def write_yolo(root: Path, split: str, name: str, image: np.ndarray, boxes: list[list[float]]) -> None:
    """Write an image and its one-class YOLO label file."""
    height, width = image.shape[:2]
    lines = [f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
             f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}" for x1, y1, x2, y2 in boxes]
    for folder in ("images", "labels"):
        (root / folder / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    (root / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def make_tiles(tiles_per_photo: int, paste_probability: float, seed: int = 0) -> None:
    """Build the YOLO dataset: tiles for training, whole photos for val and test."""
    rng = random.Random(seed)
    shutil.rmtree(TILE_ROOT, ignore_errors=True)
    train_crops, _ = gtsrb.split_by_track(gtsrb.read_crops(gtsrb.DEFAULT_ROOT, "Train.csv"))
    by_class: dict[int, list[gtsrb.SignCrop]] = {}
    for crop in train_crops:
        by_class.setdefault(crop.class_id, []).append(crop)

    pasted = 0
    for name, entry in gtsdb.load_index().items():
        split = entry["split"]
        if split == "dropped":
            continue
        photo = cv2.imread(str(gtsdb.DEFAULT_OUTPUT / "images" / f"{name}.jpg"))
        photo_boxes = [b["bbox"] for b in entry["boxes"]]
        if split != "train":
            write_yolo(TILE_ROOT, split, name, photo, photo_boxes)
            continue
        for i in range(tiles_per_photo):
            tile, boxes = cut_tile(photo, [shrink_box(b, LABEL_SHRINK) for b in photo_boxes], rng)
            if rng.random() < paste_probability:
                for _ in range(rng.randint(1, 2)):
                    class_id = rng.choice(IMPORTANT_IDS if rng.random() < 0.5 else list(by_class))
                    if rng.random() < 0.3:
                        class_id = STOP_ID
                    size = int(math.exp(rng.uniform(math.log(10), math.log(110))))
                    # Avoid enlarging tiny crops: that would teach blur, not signs.
                    sharp = [c for c in by_class[class_id] if c.roi[2] - c.roi[0] >= size * 0.7]
                    spot = _free_spot(boxes, size, rng)
                    if sharp and spot:
                        paste_sign(tile, rng.choice(sharp), *spot, size)
                        boxes.append([spot[0], spot[1], spot[0] + size, spot[1] + size])
                        pasted += 1
            write_yolo(TILE_ROOT, "train", f"{name}_{i}", tile, boxes)
    (TILE_ROOT / "data.yaml").write_text(
        f"path: {TILE_ROOT.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: traffic_sign\n")
    _logger.info("wrote %d training tiles with %d pasted signs",
                 len(list((TILE_ROOT / "images/train").iterdir())), pasted)


def train(args: argparse.Namespace) -> None:
    """Fine-tune from COCO weights with ultralytics, then ship a stripped copy."""
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    checkpoint = Path("runs") / args.name / "weights/last.pt"      # rewritten every epoch
    if args.resume:                          # continue after an interruption
        YOLO(str(checkpoint)).train(resume=True)
    else:
        _fine_tune(YOLO(args.model), args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(checkpoint, args.output)


def _fine_tune(model, args: argparse.Namespace) -> None:
    model.train(
        data=str(TILE_ROOT / "data.yaml"), imgsz=TILE, epochs=args.epochs, batch=args.batch,
        device=get_device(args.device), workers=args.workers, freeze=args.freeze,
        optimizer="AdamW", lr0=args.lr, lrf=0.05, warmup_epochs=0.5, weight_decay=5e-4,
        # Tiles already vary zoom and position. A mirrored sign is still a
        # sign, so flipping is fine for this one-class detector.
        fraction=args.fraction, mosaic=0.0, scale=0.2, translate=0.05, degrees=4.0, fliplr=0.5,
        hsv_h=0.01, hsv_s=0.5, hsv_v=0.5, erasing=0.0,
        # Ultralytics validates at the training size, which would shrink whole
        # photos to 416 px. We validate at full size in eval_signs instead.
        val=False, plots=False, save_period=1, seed=0,
        project=str(Path("runs").resolve()), name=args.name, exist_ok=True,
    )


def mine_negatives(weights: Path, classifier: Path, conf: float = 0.08, per_photo: int = 6) -> None:
    """Save detector false alarms as extra background crops for the classifier.

    A low threshold is used on purpose: the sign-like objects that nearly fool
    the detector (tail lights, posters, round windows) are the most useful
    counter-examples for stage 2.
    """
    import torch
    from ultralytics import YOLO

    from training.train_sign_classifier import HARD_NEGATIVES, full_frame_rois, overlaps_any, predict_probabilities

    detector = YOLO(str(weights))
    crops: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for name, entry in gtsdb.load_index().items():
        if entry["split"] not in crops:
            continue
        photo = cv2.imread(str(gtsdb.DEFAULT_OUTPUT / "images" / f"{name}.jpg"))
        height, width = photo.shape[:2]
        signs = np.array([b["bbox"] for b in entry["boxes"]]).reshape(-1, 4)
        found = detector.predict(photo, imgsz=832, conf=conf, verbose=False)[0].boxes.xyxy.cpu().numpy()
        for x1, y1, x2, y2 in [b for b in found if not overlaps_any(tuple(b), signs)][:per_photo]:
            # Store with a margin so that full_frame_rois (0.1..0.9) is the box.
            mx, my = (x2 - x1) / 8, (y2 - y1) / 8
            left, top = int(max(0, x1 - mx)), int(max(0, y1 - my))
            patch = photo[top:int(min(height, y2 + my)) + 1, left:int(min(width, x2 + mx)) + 1]
            crops[entry["split"]].append(cv2.resize(patch, (gtsrb.CACHE_SIZE, gtsrb.CACHE_SIZE)))
    arrays = {k: np.array(v, np.uint8).reshape(-1, gtsrb.CACHE_SIZE, gtsrb.CACHE_SIZE, 3)
              for k, v in crops.items()}
    # Some "false alarms" are real signs the annotators missed. Teaching those as
    # background would be poison, so crops the current classifier is sure about
    # are left out of train and val. The test crops stay as they are.
    checkpoint = torch.load(classifier, map_location="cpu", weights_only=True)
    model = SignNet()
    model.load_state_dict(checkpoint["state_dict"])
    for split in ("train", "val"):
        p = predict_probabilities(model, arrays[split], full_frame_rois(len(arrays[split])))
        arrays[split] = arrays[split][(p.argmax(1) == BACKGROUND_ID) | (p.max(1) < 0.9)]
    np.savez_compressed(HARD_NEGATIVES, **arrays)
    _logger.info("hard negatives: %s", {k: len(v) for k, v in arrays.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make-tiles", action="store_true", help="only build the tile dataset")
    parser.add_argument("--mine-negatives", action="store_true", help="only mine hard negatives")
    parser.add_argument("--tiles-per-photo", type=int, default=3)
    parser.add_argument("--paste-probability", type=float, default=0.5)
    parser.add_argument("--model", default="datasets/pretrained/yolo11n.pt",
                        help="'yolo11n.pt' downloads the COCO weights")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the tiles to use")
    parser.add_argument("--name", default="sign_detector", help="run folder under runs/")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--freeze", type=int, default=0, help="number of early layers kept fixed")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("weights/sign_detector.pt"))
    args = parser.parse_args()
    if args.make_tiles:
        make_tiles(args.tiles_per_photo, args.paste_probability)
    elif args.mine_negatives:
        mine_negatives(args.output, Path("weights/sign_classifier.pt"))
    else:
        train(args)


if __name__ == "__main__":
    main()
