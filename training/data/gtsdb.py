"""GTSDB street scenes: undo the damage of the public copy, then cut tiles.

GTSDB (German Traffic Sign Detection Benchmark) is 900 photos of 1360x800 px.
The official host is unreachable from the build machine, so we use the copy
committed to https://github.com/yashanksingh/Traffic-Sign-Recognition, which is
a Roboflow export with three defects:

1. every photo was *stretched* to 416x416, so round signs became tall ellipses;
2. each training photo was then replaced by two copies, each *rotated* by a
   random angle in +-15 degrees, with black corners;
3. boxes were re-drawn around the rotated boxes, which makes them too loose.

All three can be undone, because the black corners reveal the angle (see
``estimate_rotation``). What cannot be undone is the lost resolution: photos
come back at 832x490, not 1360x800.

Naming trap: GTSDB has a train folder (0-599) and a test folder (0-299), and
the export merged them, so ``100_jpg.rf.<a>`` and ``100_jpg.rf.<b>`` can be two
*different* photos. Only the pairs in the export's ``train`` folder are copies
of each other. ``restore_dataset`` merges each pair back into one photo, which
also removes any risk of a copy landing on both sides of a split.

Usage (about two minutes of CPU):
    python -m training.data.gtsdb --source <clone>/Datasets/GTSDB
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from perception.utils import get_logger

_logger = get_logger(__name__)

EXPORT_SIZE = 416                 # side of the squashed export
RESTORED_SIZE = (832, 490)        # (width, height), the original 1.7:1 aspect
MAX_ANGLE_DEG = 15.0
CATEGORIES = ("danger", "mandatory", "other", "prohibitory")  # export order
DUPLICATE_CORRELATION = 0.95      # above this, two photos show the same scene
FILL_VALUE = 114                  # YOLO's neutral grey, for corners nobody saw

DEFAULT_SOURCE = Path("datasets/signs_src/repo/Datasets/GTSDB")
DEFAULT_OUTPUT = Path("datasets/gtsdb_restored")


@lru_cache(maxsize=256)       # every photo tries the same candidate angles
def _border_distance(angle_deg: float) -> np.ndarray:
    """Distance of every pixel from the centre, measured along rotated axes.

    A square photo rotated by ``angle_deg`` covers exactly the pixels where
    this max-norm distance is below half the side length.
    """
    centre = (EXPORT_SIZE - 1) / 2
    rows, cols = np.mgrid[0:EXPORT_SIZE, 0:EXPORT_SIZE].astype(np.float32) - centre
    a = np.radians(angle_deg)
    u = cols * np.cos(a) + rows * np.sin(a)
    v = -cols * np.sin(a) + rows * np.cos(a)
    return np.maximum(np.abs(u), np.abs(v))


def estimate_rotation(image: np.ndarray, step_deg: float = 0.25) -> float:
    """Return the angle (degrees) by which an exported photo was rotated.

    For each candidate angle we know where the photo's border would be. The
    right candidate has only black outside the border and the biggest jump in
    brightness across it. A photo without black corners returns 0.
    """
    brightness = image.max(axis=2).astype(np.float32)
    half = EXPORT_SIZE / 2
    best_angle, best_jump = 0.0, 10.0     # demand a visible edge to claim a rotation
    for angle in np.arange(-MAX_ANGLE_DEG - 0.5, MAX_ANGLE_DEG + 0.51, step_deg):
        distance = _border_distance(angle)
        outside = distance > half + 2
        if outside.sum() < 20 or (brightness[outside] < 16).mean() < 0.97:
            continue
        inner_rim = brightness[(distance > half - 3) & (distance < half - 0.5)]
        outer_rim = brightness[(distance > half + 1.5) & (distance < half + 6)]
        # Clipping stops one bright sky edge from outvoting three dark ones.
        jump = inner_rim.clip(0, 60).mean() - outer_rim.clip(0, 60).mean()
        if jump > best_jump:
            best_angle, best_jump = float(angle), float(jump)
    return best_angle


def unrotate_box(cx: float, cy: float, w: float, h: float, angle_deg: float
                 ) -> tuple[float, float, float, float]:
    """Recover the original centre/size of a box from its rotated enclosure.

    The export replaced a w0 x h0 box by the upright box around its rotated
    corners:  w = w0*c + h0*s,  h = w0*s + h0*c  (c = cos|a|, s = sin|a|).
    Solving that 2x2 system gives the original size back.
    """
    a = np.radians(angle_deg)
    centre = EXPORT_SIZE / 2
    dx, dy = cx - centre, cy - centre
    cx0 = dx * np.cos(a) + dy * np.sin(a) + centre
    cy0 = -dx * np.sin(a) + dy * np.cos(a) + centre
    c, s = np.cos(a), abs(np.sin(a))
    det = c * c - s * s
    return cx0, cy0, (w * c - h * s) / det, (h * c - w * s) / det


def _restoring_transform(angle_deg: float) -> np.ndarray:
    """2x3 affine: undo the rotation, then undo the squash (in one resampling)."""
    a = np.radians(angle_deg)
    centre = EXPORT_SIZE / 2
    rotate = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    to_centre = np.array([[1, 0, -centre], [0, 1, -centre], [0, 0, 1.0]])
    stretch = np.array([[RESTORED_SIZE[0] / EXPORT_SIZE, 0, RESTORED_SIZE[0] / 2],
                        [0, RESTORED_SIZE[1] / EXPORT_SIZE, RESTORED_SIZE[1] / 2],
                        [0, 0, 1.0]])
    return (stretch @ rotate @ to_centre)[:2]


def restore_photo(copies: list[np.ndarray], angles: list[float]) -> np.ndarray:
    """Merge the rotated copies of one photo into a single upright photo.

    Averaging also fills most black corners: the two copies were rotated by
    different angles, so they usually lack different corners.
    """
    total = np.zeros((RESTORED_SIZE[1], RESTORED_SIZE[0], 3), np.float32)
    weight = np.zeros((RESTORED_SIZE[1], RESTORED_SIZE[0], 1), np.float32)
    for image, angle in zip(copies, angles):
        inside = (_border_distance(angle) < EXPORT_SIZE / 2 - 2.5).astype(np.float32)
        transform = _restoring_transform(angle)
        warped = cv2.warpAffine(image, transform, RESTORED_SIZE, flags=cv2.INTER_CUBIC)
        valid = cv2.warpAffine(inside, transform, RESTORED_SIZE, flags=cv2.INTER_NEAREST)
        total += warped * valid[..., None]
        weight += valid[..., None]
    merged = np.where(weight > 0, total / np.maximum(weight, 1), FILL_VALUE)
    return merged.clip(0, 255).astype(np.uint8)


def read_yolo_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read ``class cx cy w h`` rows (fractions of the image size)."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            class_id, *box = line.split()
            rows.append((int(class_id), *(float(v) for v in box)))
    return rows


def _restore_boxes(label_path: Path, angle: float) -> list[dict]:
    boxes = []
    sx, sy = RESTORED_SIZE[0] / EXPORT_SIZE, RESTORED_SIZE[1] / EXPORT_SIZE
    for class_id, *box in read_yolo_labels(label_path):
        cx, cy, w, h = unrotate_box(*(v * EXPORT_SIZE for v in box), angle)
        x1, x2 = np.clip([(cx - w / 2) * sx, (cx + w / 2) * sx], 0, RESTORED_SIZE[0])
        y1, y2 = np.clip([(cy - h / 2) * sy, (cy + h / 2) * sy], 0, RESTORED_SIZE[1])
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            boxes.append({"category": CATEGORIES[class_id],
                          "bbox": [round(float(v), 1) for v in (x1, y1, x2, y2)]})
    return boxes


def _scene_signature(photo: np.ndarray) -> np.ndarray:
    """Tiny normalised grey thumbnail; dot product of two = correlation."""
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    # The rim is dropped because it may hold grey filler from the restoration.
    thumb = cv2.resize(grey, (32, 20), interpolation=cv2.INTER_AREA)[2:-2, 3:-3]
    vector = thumb.astype(np.float32).ravel()
    vector -= vector.mean()
    return vector / (np.linalg.norm(vector) + 1e-6)


def drop_cross_split_duplicates(index: dict[str, dict], signatures: dict[str, np.ndarray]) -> int:
    """Remove photos whose twin (a frame taken moments apart) is held out.

    Test wins over val, and val wins over train, so the held-out sets stay
    whole and only easier-to-spare photos are dropped. Returns how many.
    """
    dropped = 0
    for held_out, sources in (("test", ("val", "train")), ("val", ("train",))):
        kept = np.stack([signatures[n] for n, e in index.items() if e["split"] == held_out])
        for entry_name, entry in index.items():
            if entry["split"] in sources and (kept @ signatures[entry_name]).max() > DUPLICATE_CORRELATION:
                entry["split"] = "dropped"
                dropped += 1
    return dropped


def restore_dataset(source: Path, output: Path, val_photos: int = 70, seed: int = 0) -> dict:
    """Write upright photos plus ``annotations.json``; return that index.

    Split: the export's test photos stay the test set. Its ``valid`` folder
    (218 photos) is larger than we need for early stopping, so all but
    ``val_photos`` of it joins the training set.
    """
    exported_valid = sorted((source / "valid/images").iterdir())
    random.Random(seed).shuffle(exported_valid)
    to_train = set(exported_valid[val_photos:])

    index: dict[str, dict] = {}
    signatures: dict[str, np.ndarray] = {}
    for folder in ("train", "valid", "test"):
        photos: dict[str, list[Path]] = defaultdict(list)
        for path in sorted((source / folder / "images").iterdir()):
            photos[path.name.split("_jpg.rf.")[0]].append(path)
        # Outside `train`, equal numbers are different photos, never copies.
        groups = (list(photos.values()) if folder == "train"
                  else [[p] for paths in photos.values() for p in paths])
        for paths in groups:
            images = [cv2.imread(str(p)) for p in paths]
            angles = [estimate_rotation(image) for image in images]
            split = {"train": "train", "test": "test"}.get(
                folder, "train" if paths[0] in to_train else "val")
            name = f"{folder}_{paths[0].stem.replace('_jpg.rf.', '_')[:12]}"
            label = source / folder / "labels" / f"{paths[0].stem}.txt"
            index[name] = {"split": split, "angles": angles,
                           "boxes": _restore_boxes(label, angles[0])}
            photo = restore_photo(images, angles)
            signatures[name] = _scene_signature(photo)
            target = output / "images" / f"{name}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    dropped = drop_cross_split_duplicates(index, signatures)
    _logger.info("dropped %d photos that nearly duplicate a held-out one", dropped)
    (output / "annotations.json").write_text(json.dumps(index))
    return index


def load_index(root: Path = DEFAULT_OUTPUT) -> dict[str, dict]:
    """Load the annotations written by ``restore_dataset``."""
    path = root / "annotations.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m training.data.gtsdb` first.")
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-photos", type=int, default=70)
    args = parser.parse_args()
    index = restore_dataset(args.source, args.output, args.val_photos)
    for split in ("train", "val", "test"):
        entries = [e for e in index.values() if e["split"] == split]
        _logger.info("%-5s %d photos, %d signs", split, len(entries),
                     sum(len(e["boxes"]) for e in entries))


if __name__ == "__main__":
    main()
