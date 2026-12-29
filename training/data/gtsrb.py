"""GTSRB sign crops: index, leak-free split, and a compact in-memory cache.

GTSRB (German Traffic Sign Recognition Benchmark) has 43 classes, 39,209
training crops and 12,630 official test crops. Source used here: the copy
committed to https://github.com/yashanksingh/Traffic-Sign-Recognition.

Two traps this module handles:

* Files are named ``<class>_<track>_<frame>.png``. A *track* is ~30 video
  frames of ONE physical sign, so frames of a track are near-identical. A
  random split would put twins in train and validation and report a fantasy
  accuracy; ``split_by_track`` keeps each track on one side.
* Listing the class folders alphabetically gives 0, 1, 10, 11, ..., 2, 20, ...
  A model trained on those indices predicts scrambled classes. We take the
  class id from the CSV files and never from folder order.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from perception.models.signnet import NUM_SIGN_CLASSES

DEFAULT_ROOT = Path("datasets/signs_src/repo/Datasets/GTSRB")
CACHE_SIZE = 64          # crops are stored at 64x64, margins included


@dataclass(frozen=True)
class SignCrop:
    """One GTSRB image. ``roi`` is the tight sign box in pixels (x1,y1,x2,y2)."""

    path: Path
    class_id: int
    track: str           # "" for official test images, whose tracks are secret
    size: tuple[int, int]
    roi: tuple[int, int, int, int]


def read_crops(root: Path, csv_name: str) -> list[SignCrop]:
    """Read ``Train.csv`` or ``Test.csv``."""
    crops = []
    with open(root / csv_name, newline="") as handle:
        for row in csv.DictReader(handle):
            path = root / row["Path"]
            is_train = row["Path"].startswith("Train")
            crops.append(SignCrop(
                path=path,
                class_id=int(row["ClassId"]),
                track="_".join(path.stem.split("_")[:2]) if is_train else "",
                size=(int(row["Width"]), int(row["Height"])),
                roi=tuple(int(row[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2")),
            ))
    return crops


def split_by_track(crops: list[SignCrop], val_fraction: float = 0.12, seed: int = 0
                   ) -> tuple[list[SignCrop], list[SignCrop]]:
    """Split so that every physical sign is entirely in train or entirely in val.

    Done per class, with at least one validation track each: the rarest classes
    have only 7 tracks and could otherwise be missing from validation.
    """
    rng = random.Random(seed)
    val_tracks: set[str] = set()
    for class_id in range(NUM_SIGN_CLASSES):
        tracks = sorted({c.track for c in crops if c.class_id == class_id})
        rng.shuffle(tracks)
        val_tracks.update(tracks[:max(1, round(len(tracks) * val_fraction))])
    train = [c for c in crops if c.track not in val_tracks]
    val = [c for c in crops if c.track in val_tracks]
    return train, val


def load_arrays(crops: list[SignCrop]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load crops as (images N,64,64,3 uint8 BGR; rois N,4 in 0..1; labels N).

    The whole image is kept, margin included, so that training can jitter the
    crop window around ``roi`` the way an imperfect detector would.
    """
    images = np.empty((len(crops), CACHE_SIZE, CACHE_SIZE, 3), np.uint8)
    rois = np.empty((len(crops), 4), np.float32)
    for i, crop in enumerate(crops):
        image = cv2.imread(str(crop.path))
        height, width = image.shape[:2]
        shrink = max(height, width) > CACHE_SIZE
        images[i] = cv2.resize(image, (CACHE_SIZE, CACHE_SIZE),
                               interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        x1, y1, x2, y2 = crop.roi
        rois[i] = (x1 / width, y1 / height, x2 / width, y2 / height)
    return images, rois, np.array([c.class_id for c in crops], np.int64)
