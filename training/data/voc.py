"""PASCAL VOC2007: ordinary photos, used to stop the detector from forgetting.

Fine-tuned on dash-cam images alone, the network lost people and buses that fill
the picture (pedestrian AP50 on COCO photos fell from 0.85 to 0.34). VOC has
human boxes for exactly those: large, close, any background. VOC's "train" list
goes into the training mix; its "val" list is only ever scored. Stock YOLO11 saw
COCO but not VOC, so unlike coco128 this test is fair to both models.

    python -m training.data.voc          # download, ~440 MB
"""

from __future__ import annotations

import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile

import numpy as np

from perception.detector import ALIASES, DETECTOR_CLASSES
from training.data.kitti import DATASETS, LabelledFrame
from training.detector_teacher import merge_riders

ARCHIVE_URL = ("https://github.com/ultralytics/assets/releases/download/v0.0.0/"
               "VOCtrainval_06-Nov-2007.zip")
VOC_ROOT = DATASETS / "voc2007" / "VOCdevkit" / "VOC2007"
PEDESTRIAN = DETECTOR_CLASSES.index("pedestrian")


def download() -> None:
    """Fetch and unpack the archive if it is not there yet."""
    if VOC_ROOT.exists():
        return
    archive = DATASETS / "voc2007_raw" / "voc2007.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(ARCHIVE_URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(DATASETS / "voc2007")


def load_image(image_id: str) -> LabelledFrame:
    """Read one image's boxes. Objects marked "difficult" become ignore regions."""
    root = ElementTree.parse(VOC_ROOT / "Annotations" / f"{image_id}.xml").getroot()
    boxes, classes, ignore = [], [], []
    for item in root.iter("object"):
        alias = ALIASES.get(item.findtext("name", ""))
        if alias is None:
            continue
        box = [float(item.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
        if item.findtext("difficult") == "1":
            ignore.append(box)
        else:
            boxes.append(box)
            classes.append(DETECTOR_CLASSES.index(alias))
    merged, ids, _ = merge_riders(np.array(boxes, float).reshape(-1, 4),
                                  np.array(classes, int), np.ones(len(boxes)))
    size = (int(root.findtext("size/width")), int(root.findtext("size/height")))
    return LabelledFrame(VOC_ROOT / "JPEGImages" / f"{image_id}.jpg", size, merged, ids,
                         np.array(ignore, float).reshape(-1, 4))


def road_user_images(split: str, count: int | None = None) -> list[LabelledFrame]:
    """Images of a VOC list ("train"/"val") that show road users.

    With ``count``, images with a vehicle come first: VOC has plenty of people
    in living rooms, and few buses.
    """
    ids = (VOC_ROOT / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    frames = [f for f in map(load_image, ids) if len(f.classes)]
    if count is not None:
        frames.sort(key=lambda f: bool((f.classes == PEDESTRIAN).all()))
    return frames[:count]


if __name__ == "__main__":
    download()
    for name in ("train", "val"):
        found = road_user_images(name)
        counts = np.bincount(np.concatenate([f.classes for f in found]),
                             minlength=len(DETECTOR_CLASSES))
        print(name, len(found), dict(zip(DETECTOR_CLASSES, counts.tolist())))
