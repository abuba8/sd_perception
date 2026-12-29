"""KITTI object detection: download, honest split, labels in our vocabulary.

Source: the YOLO-format archive published by Ultralytics (7481 real frames from
Karlsruhe, 1242x375). Its own train/val folders are a *random* 80/20 split, but
the frames come from video: a random split puts near-identical neighbours on
both sides and inflates every score. We ignore those folders and use the
"Chen split" (3712 train / 3769 val) that the 3D-detection literature uses,
because no video sequence appears on both sides of it.

    python -m training.data.kitti        # download and unpack, ~390 MB
"""

from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from perception.detector import ALIASES, DETECTOR_CLASSES, REPO_ROOT

DATASETS = REPO_ROOT / "datasets"
KITTI_ROOT = DATASETS / "kitti"
SPLIT_ROOT = DATASETS / "kitti_splits"
ARCHIVE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip"
SPLIT_URL = ("https://raw.githubusercontent.com/open-mmlab/OpenPCDet/master/"
             "data/kitti/ImageSets/{split}.txt")

# Label ids used in the archive. "misc" (trailers, caravans) has no counterpart
# in our vocabulary: it is neither a target nor clean background, so it becomes
# an ignore region.
KITTI_NAMES = ("car", "van", "truck", "pedestrian", "person_sitting", "cyclist",
               "tram", "misc")


@dataclass
class LabelledFrame:
    """One image with its boxes in pixels, classes as DETECTOR_CLASSES ids."""

    path: Path
    size: tuple[int, int]            # (width, height)
    boxes: np.ndarray                # (N, 4) x1 y1 x2 y2
    classes: np.ndarray              # (N,) int
    ignore: np.ndarray               # (M, 4) regions neither object nor background


def download() -> None:
    """Fetch the images, labels and split lists if they are not there yet."""
    SPLIT_ROOT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        target = SPLIT_ROOT / f"{split}.txt"
        if not target.exists():
            urllib.request.urlretrieve(SPLIT_URL.format(split=split), target)
    if not (KITTI_ROOT / "images").exists():
        archive = DATASETS / "kitti_raw" / "kitti.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            urllib.request.urlretrieve(ARCHIVE_URL, archive)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(KITTI_ROOT)


def split_ids(split: str) -> list[str]:
    """Frame ids ("000123") of the sequence-disjoint "train" or "val" split."""
    return (SPLIT_ROOT / f"{split}.txt").read_text().split()


@lru_cache(maxsize=1)
def _image_index() -> dict[str, Path]:
    """Frame id -> image path, across both of the archive's folders."""
    return {p.stem: p for p in (KITTI_ROOT / "images").glob("*/*.png")}


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) from the file header, without decoding the pixels.

    PIL recognises the format by content. That matters here: the archive's
    ``.png`` files are JPEGs inside.
    """
    with Image.open(path) as image:
        return image.size


def load_frame(frame_id: str) -> LabelledFrame:
    """Read one frame's labels and translate them to our classes."""
    path = _image_index()[frame_id]
    width, height = image_size(path)
    label_path = KITTI_ROOT / "labels" / path.parent.name / f"{frame_id}.txt"
    text = label_path.read_text() if label_path.exists() else ""
    rows = np.array([line.split() for line in text.splitlines() if line],
                    dtype=float).reshape(-1, 5)

    # YOLO rows are (class, centre x, centre y, w, h), normalised to 0..1.
    centre = rows[:, 1:3] * (width, height)
    half = rows[:, 3:5] * (width, height) / 2
    boxes = np.concatenate([centre - half, centre + half], axis=1)

    names = [KITTI_NAMES[int(c)] for c in rows[:, 0]]
    known = np.array([n in ALIASES for n in names], dtype=bool)
    classes = np.array([DETECTOR_CLASSES.index(ALIASES[n]) for n in names if n in ALIASES],
                       dtype=int)
    return LabelledFrame(path, (width, height), boxes[known], classes, boxes[~known])


if __name__ == "__main__":
    download()
    for name in ("train", "val"):
        frames = [load_frame(i) for i in split_ids(name)]
        counts = np.bincount(np.concatenate([f.classes for f in frames]),
                             minlength=len(DETECTOR_CLASSES))
        print(name, len(frames), dict(zip(DETECTOR_CLASSES, counts.tolist())))
