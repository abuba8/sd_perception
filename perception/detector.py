"""Road-user detection: a YOLO11 network behind one small, stable interface.

The rest of the stack only ever sees the five names in ``DETECTOR_CLASSES``.
Which weights are loaded (stock COCO with 80 classes, or our fine-tuned model
with 5) is a detail hidden here: ``build_class_map`` matches the class *names*
stored inside the checkpoint against ``ALIASES``, so swapping weights never
needs a code change.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from perception.types import (
    CLASS_CAR,
    CLASS_CYCLIST,
    CLASS_PEDESTRIAN,
    CLASS_TRAFFIC_LIGHT,
    CLASS_TRUCK,
    BBox,
    Detection,
)
from perception.utils import get_device, get_logger

_logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Order matters: the index is Detection.class_id and the label id we train with.
DETECTOR_CLASSES: tuple[str, ...] = (
    CLASS_CAR,
    CLASS_TRUCK,
    CLASS_PEDESTRIAN,
    CLASS_CYCLIST,
    CLASS_TRAFFIC_LIGHT,
)

# Dataset vocabulary -> our vocabulary. COCO labels a bicycle and its rider as
# two objects, KITTI as one "cyclist"; mapping the two-wheeler to cyclist is the
# closest a COCO model can get. Vans behave like cars for a controller (same
# height, same speeds), so they are not "truck", which means "big vehicle".
ALIASES: dict[str, str] = {
    "car": CLASS_CAR,
    "van": CLASS_CAR,
    "truck": CLASS_TRUCK,
    "bus": CLASS_TRUCK,
    "train": CLASS_TRUCK,
    "tram": CLASS_TRUCK,
    "person": CLASS_PEDESTRIAN,
    "pedestrian": CLASS_PEDESTRIAN,
    "person_sitting": CLASS_PEDESTRIAN,
    "bicycle": CLASS_CYCLIST,
    "motorcycle": CLASS_CYCLIST,
    "motorbike": CLASS_CYCLIST,
    "cyclist": CLASS_CYCLIST,
    "traffic_light": CLASS_TRAFFIC_LIGHT,
}

# Where far lights appear, as fractions (x0, y0, x1, y1) of the frame: straight
# ahead and just above the horizon. Half the width, so shown at twice the scale.
FAR_WINDOW = (0.25, 0.10, 0.75, 0.55)


def build_class_map(model_names: dict[int, str]) -> dict[int, int]:
    """Map a checkpoint's class ids to indices into ``DETECTOR_CLASSES``.

    Ids whose name is not in ``ALIASES`` (COCO's "banana") are left out, which
    tells the detector to ignore them.
    """
    mapping: dict[int, int] = {}
    for model_id, name in model_names.items():
        alias = ALIASES.get(name.strip().lower().replace(" ", "_"))
        if alias is not None:
            mapping[int(model_id)] = DETECTOR_CLASSES.index(alias)
    if not mapping:
        raise ValueError("Weights contain no road-user classes: "
                         f"{list(model_names.values())[:10]}")
    return mapping


def resolve_weights(weights: str | Path) -> Path:
    """Find a weights file given as an absolute, cwd- or repo-relative path."""
    path = Path(weights).expanduser()
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    if not path.is_file():
        # ultralytics would silently try to download it; a typo should fail.
        raise FileNotFoundError(f"Detector weights not found: {weights}")
    return path


def far_window(frame_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """``FAR_WINDOW`` in pixels: x0, y0, x1, y1."""
    height, width = frame_bgr.shape[:2]
    return tuple(int(f * side) for f, side in zip(FAR_WINDOW, (width, height, width, height)))


def merge_lights(near: list[Detection], far: list[Detection]) -> list[Detection]:
    """Add lights from the zoomed pass that the full-frame pass did not find.

    Two boxes are the same light if the centre of one lies inside the other.
    That is more forgiving than IoU, which is erratic for 10-pixel boxes.
    """
    def inside(point: tuple[float, float], box: BBox) -> bool:
        return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

    known = [d for d in near if d.class_name == CLASS_TRAFFIC_LIGHT]
    new = [d for d in far if not any(inside(d.center, k.bbox) or inside(k.center, d.bbox)
                                     for k in known)]
    return sorted(near + new, key=lambda d: -d.confidence)


class RoadUserDetector:
    """Finds cars, trucks, pedestrians, cyclists and traffic lights.

    Lights get two concessions, because braking from 50 km/h means seeing them
    from about 45 m, where they are 10-20 pixels tall: a lower threshold
    (``light_conf``; confirm over a few frames before acting on it), and with
    ``zoom_lights`` a second look at an enlarged ``FAR_WINDOW``.
    """

    def __init__(self, weights: str | Path = "weights/detector.pt",
                 device: str = "auto", conf: float = 0.35, iou: float = 0.5,
                 imgsz: int = 640, light_conf: float = 0.25,
                 zoom_lights: bool = True) -> None:
        # Imported here so that tests of the pure functions above stay fast.
        from ultralytics import YOLO

        self.device = get_device(device)
        self.conf = conf
        self.light_conf = light_conf
        self.zoom_lights = zoom_lights
        self.iou = iou
        self.imgsz = imgsz
        self._model = YOLO(str(resolve_weights(weights)), task="detect")
        self._class_map = build_class_map(self._model.names)
        light = DETECTOR_CLASSES.index(CLASS_TRAFFIC_LIGHT)
        self._light_ids = [k for k, v in self._class_map.items() if v == light]
        _logger.info("Detector %s on %s, imgsz %d", Path(weights).name,
                     self.device, imgsz)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect road users in one BGR frame, most confident first."""
        found = self._run(frame_bgr, list(self._class_map))
        if not self.zoom_lights or not self._light_ids:
            return found

        x0, y0, x1, y1 = far_window(frame_bgr)
        far = []
        for d in self._run(frame_bgr[y0:y1, x0:x1], self._light_ids):
            left, top, right, bottom = d.bbox
            # A light cut by the window's edge is left to the full-frame pass.
            if left > 0 and top > 0 and right < x1 - x0 and bottom < y1 - y0:
                far.append(replace(d, bbox=(left + x0, top + y0, right + x0, bottom + y0)))
        return merge_lights(found, far)

    def _infer(self, image: np.ndarray,
               model_classes: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One pass through the network, which resizes the image to ``imgsz``.

        Returns boxes (N, 4) in image pixels, scores (N,) and class ids (N,).
        """
        # agnostic_nms: several model classes can map to one of ours (bus and
        # truck), and per-class NMS would then keep two boxes for one vehicle.
        result = self._model.predict(
            image, imgsz=self.imgsz, conf=min(self.conf, self.light_conf), iou=self.iou,
            classes=model_classes, agnostic_nms=True,
            device=self.device, verbose=False)[0]
        return (result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy().astype(int))

    def _run(self, image: np.ndarray, model_classes: list[int]) -> list[Detection]:
        """Detections in one picture."""
        boxes, scores, model_ids = self._infer(image, model_classes)
        height, width = image.shape[:2]
        boxes = boxes.round().astype(int)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)

        detections = []
        for box, score, model_id in zip(boxes, scores, model_ids):
            needed = self.light_conf if model_id in self._light_ids else self.conf
            if score < needed:
                continue
            class_id = self._class_map[int(model_id)]
            detections.append(Detection(
                class_id=class_id, class_name=DETECTOR_CLASSES[class_id],
                confidence=float(score), bbox=tuple(int(v) for v in box)))
        return detections
