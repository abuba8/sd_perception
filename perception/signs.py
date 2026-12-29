"""Traffic signs and traffic-light state.

Signs use two networks, each trained on the data it needs:

1. a one-class YOLO11n finds "a traffic sign" in the whole frame;
2. SignNet, a small CNN, names each cropped sign (43 GTSRB classes, or
   "background" for a false alarm).

GTSDB has 1,200 signs in street photos, far too few for 43 detector classes,
while GTSRB has 39,000 labelled crops but no street context. Splitting the job
lets each stage learn from the dataset that is rich in what it needs.

A wrong speed limit is worse than no speed limit, so stage 2 may abstain: only
confident answers become "stop", "yield" or "speed_limit". Everything else is
reported as "other", which the controller ignores.

``classify_light_state`` reads a traffic light with plain colour + position
rules. A lamp is a simple, standardised object, so no network is needed.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from perception.sign_classes import (
    BACKGROUND_ID, INPUT_SIZE, SIGN_NAMES, SPEED_LIMITS_KMH, STOP_ID, YIELD_ID,
)
from perception.types import BBox, TrafficSign
from perception.utils import get_device, get_logger

_logger = get_logger(__name__)
_REPO_ROOT = Path(__file__).resolve().parent.parent

CROP_PADDING = 1.05          # enlarge the detector's box a little before cropping
MIN_CLASS_CONFIDENCE = 0.80  # below this the sign's name is not trusted
MIN_READABLE_PX = 9          # smaller signs hold too few pixels to be read
# Distant signs sit near the horizon, close to the middle of the frame. That
# part is searched a second time, enlarged. Fractions of the frame: x1, y1, x2, y2.
FAR_WINDOW = (0.22, 0.24, 0.78, 0.58)
FAR_ZOOM = 2.0               # enlargement relative to the first, whole-frame look
MERGE_IOU = 0.4              # boxes from the two looks overlapping more are one sign
UNKNOWN_LABEL = "Unknown sign"

_BUILD_HINT = {
    "sign_detector.pt": "python -m training.train_sign_detector",
    "sign_classifier.pt": "python -m training.train_sign_classifier",
}


def _require_weights(path: str | Path) -> Path:
    """Resolve a weights path (relative to the cwd or the repo) or explain what to do."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = _REPO_ROOT / path
    if not path.exists():
        hint = _BUILD_HINT.get(path.name, "the scripts in training/")
        raise FileNotFoundError(f"Sign weights not found: {path}. Train them with `{hint}`.")
    return path


def sign_from_class(class_id: int, class_confidence: float, detector_confidence: float,
                    bbox: BBox) -> TrafficSign | None:
    """Turn a class id into what the car needs to know. None = not a sign."""
    if class_id == BACKGROUND_ID:
        return None
    confidence = float(detector_confidence * class_confidence)
    readable = min(bbox[2] - bbox[0], bbox[3] - bbox[1]) >= MIN_READABLE_PX
    if class_confidence < MIN_CLASS_CONFIDENCE or not readable:
        return TrafficSign("other", UNKNOWN_LABEL, confidence, bbox)
    label = SIGN_NAMES[class_id]
    if class_id == STOP_ID:
        return TrafficSign("stop", label, confidence, bbox)
    if class_id == YIELD_ID:
        return TrafficSign("yield", label, confidence, bbox)
    if class_id in SPEED_LIMITS_KMH:
        return TrafficSign("speed_limit", label, confidence, bbox,
                           speed_limit_kmh=SPEED_LIMITS_KMH[class_id])
    return TrafficSign("other", label, confidence, bbox)


def crop_sign(frame_bgr: np.ndarray, bbox: tuple[float, ...], padding: float = CROP_PADDING) -> np.ndarray:
    """Cut a slightly enlarged box and resize it to SignNet's input size."""
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w, half_h = (x2 - x1) * padding / 2, (y2 - y1) * padding / 2
    left, right = int(max(0, cx - half_w)), int(min(width, np.ceil(cx + half_w)))
    top, bottom = int(max(0, cy - half_h)), int(min(height, np.ceil(cy + half_h)))
    patch = frame_bgr[top:max(bottom, top + 1), left:max(right, left + 1)]
    shrink = max(patch.shape[:2]) > INPUT_SIZE
    return cv2.resize(patch, (INPUT_SIZE, INPUT_SIZE),
                      interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def sign_batch(frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """SignNet's input: RGB crops (N, 3, 40, 40), scaled to 0..1."""
    crops = np.stack([crop_sign(frame_bgr, box) for box in boxes])
    return crops[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255


def far_look(frame_bgr: np.ndarray, imgsz: int) -> tuple[tuple[int, int, int, int], int]:
    """``FAR_WINDOW`` in pixels, and the network input width for the enlarged look at it."""
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = (int(f * side) for f, side in zip(FAR_WINDOW, (width, height, width, height)))
    # The network's input side must be a multiple of its largest stride, 32.
    return (x1, y1, x2, y2), round(imgsz * FAR_ZOOM * (x2 - x1) / max(width, height) / 32) * 32


def touches_edge(boxes: np.ndarray, window: tuple[int, int, int, int], margin: float = 2.0) -> np.ndarray:
    """Which boxes reach the window's edge, i.e. probably show half a sign."""
    x1, y1, x2, y2 = window
    return ((boxes[:, 0] < x1 + margin) | (boxes[:, 1] < y1 + margin)
            | (boxes[:, 2] > x2 - margin) | (boxes[:, 3] > y2 - margin))


def merge_boxes(boxes: np.ndarray, confidences: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Non-maximum suppression: of overlapping boxes keep the most confident."""
    kept: list[int] = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in np.argsort(-confidences):
        if kept:
            others = boxes[kept]
            overlap = np.clip(np.minimum(others[:, 2:], boxes[i, 2:])
                              - np.maximum(others[:, :2], boxes[i, :2]), 0, None).prod(axis=1)
            if (overlap / (areas[kept] + areas[i] - overlap)).max() > MERGE_IOU:
                continue
        kept.append(int(i))
    return boxes[kept], confidences[kept]


class SignPerception:
    """Detect and name the traffic signs in a frame."""

    def __init__(self, detector_weights: str = "weights/sign_detector.pt",
                 classifier_weights: str = "weights/sign_classifier.pt",
                 device: str = "auto", conf: float = 0.35, imgsz: int | None = None,
                 look_far: bool = True) -> None:
        """``imgsz`` is the detector's input width; None picks it per frame size.

        ``look_far`` adds the enlarged second look at ``FAR_WINDOW``. It costs
        about 75% more detector time and roughly doubles the reading distance.
        """
        detector_path = _require_weights(detector_weights)
        classifier_path = _require_weights(classifier_weights)
        import torch
        from ultralytics import YOLO

        from perception.models.signnet import SignNet

        self._torch = torch
        self.device = get_device(device)
        self.conf = conf
        self.imgsz = imgsz
        self.look_far = look_far
        self._detector = YOLO(str(detector_path))
        checkpoint = torch.load(classifier_path, map_location="cpu", weights_only=True)
        self._classifier = SignNet()
        self._classifier.load_state_dict(checkpoint["state_dict"])
        self._classifier.to(self.device).eval()
        _logger.info("Sign perception ready on %s", self.device)

    def _input_size(self, frame_bgr: np.ndarray) -> int:
        """Native resolution between 640 and 960 px: signs are small, pixels matter."""
        return self.imgsz or int(np.clip(max(frame_bgr.shape[:2]), 640, 960))

    def _run_detector(self, image: np.ndarray, imgsz: int) -> tuple[np.ndarray, np.ndarray]:
        result = self._detector.predict(image, imgsz=imgsz, conf=self.conf, iou=0.5,
                                        device=self.device, verbose=False)[0]
        return result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()

    def find_boxes(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stage 1: return boxes (N,4) in pixels and confidences (N,)."""
        imgsz = self._input_size(frame_bgr)
        boxes, confidences = self._run_detector(frame_bgr, imgsz)
        if not self.look_far:
            return boxes, confidences
        (x1, y1, x2, y2), far_imgsz = far_look(frame_bgr, imgsz)
        far_boxes, far_confidences = self._run_detector(frame_bgr[y1:y2, x1:x2], far_imgsz)
        far_boxes = far_boxes + np.array([x1, y1, x1, y1], np.float32)
        whole = ~touches_edge(far_boxes, (x1, y1, x2, y2))
        return merge_boxes(np.concatenate([boxes, far_boxes[whole]]),
                           np.concatenate([confidences, far_confidences[whole]]))

    def classify(self, frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Stage 2: return class probabilities (N,44) for the given boxes."""
        if len(boxes) == 0:
            return np.zeros((0, BACKGROUND_ID + 1), np.float32)
        rgb = self._torch.from_numpy(sign_batch(frame_bgr, boxes))
        with self._torch.inference_mode():
            return self._classifier(rgb.to(self.device)).softmax(dim=1).cpu().numpy()

    def detect(self, frame_bgr: np.ndarray) -> list[TrafficSign]:
        """Return the signs in a BGR frame, most confident first."""
        boxes, box_confidences = self.find_boxes(frame_bgr)
        signs = []
        for box, box_confidence, probabilities in zip(
                boxes, box_confidences, self.classify(frame_bgr, boxes)):
            class_id = int(probabilities.argmax())
            sign = sign_from_class(class_id, float(probabilities[class_id]), float(box_confidence),
                                   tuple(int(round(v)) for v in box))
            if sign is not None:
                signs.append(sign)
        return sorted(signs, key=lambda s: -s.confidence)


# --------------------------------------------------------------------------- #
# Traffic-light state
# --------------------------------------------------------------------------- #
_LIGHT_ORDER = ("red", "yellow", "green")    # top to bottom, or left to right
_MIN_LAMP_EVIDENCE = 0.02                    # share of a third that must glow
_MIN_LIGHT_CONFIDENCE = 0.55


def _glow_by_colour(hsv: np.ndarray) -> dict[str, np.ndarray]:
    """Per pixel and colour: how strongly it looks like a lit lamp (0..1)."""
    hue, saturation, value = (hsv[..., i].astype(np.float32) for i in range(3))
    # Bright AND colourful. A switched-off lens is colourful but dark; clouds are
    # bright but pale. The limits are low because distant real lamps are dim
    # (red around V=90) or over-exposed to near-white (green around S=40).
    glow = np.clip((value - 60) / 90, 0, 1) * np.clip((saturation - 25) / 90, 0, 1)
    # Yellow lamps are the brightest of the three, and dim yellow is usually a
    # sunlit yellow housing, so yellow must pass a higher bar.
    bright_yellow = np.clip((value - 150) / 70, 0, 1)
    ranges = {                                # OpenCV hue runs 0..180
        "red": (hue <= 10) | (hue >= 160),
        "yellow": bright_yellow * ((hue > 10) & (hue <= 35)),
        "green": (hue >= 42) & (hue <= 97),
    }
    return {colour: glow * mask for colour, mask in ranges.items()}


def classify_light_state(frame_bgr: np.ndarray, bbox: BBox) -> tuple[str, float]:
    """Read a traffic light: ("red" | "yellow" | "green" | "unknown", confidence).

    The housing is divided into three equal cells. A colour only counts when it
    glows in *its own* cell (red on top, green at the bottom) and glows there
    more than in the other two. That second condition cancels anything spread
    over the whole box, such as a yellow housing or trees behind it.

    Red and yellow lit together (Germany: "get ready") is reported as red,
    because the car must still wait.
    """
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    patch = frame_bgr[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if patch.shape[0] < 6 or patch.shape[1] < 3:
        return "unknown", 0.0
    if patch.shape[1] > 1.3 * patch.shape[0]:         # horizontal light, red on the left
        patch = patch.transpose(1, 0, 2)
    hsv = cv2.cvtColor(cv2.resize(patch, (24, 60), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)

    scores = {}
    for position, colour in enumerate(_LIGHT_ORDER):
        cells = _glow_by_colour(hsv)[colour].reshape(3, 20, 24).mean(axis=(1, 2))
        elsewhere = (cells.sum() - cells[position]) / 2
        scores[colour] = max(0.0, float(cells[position] - elsewhere))

    # Comparable amounts are required, or the orange rim of a lone yellow lamp
    # spilling into the red cell would pass for red + yellow.
    if min(scores["red"], scores["yellow"]) >= max(_MIN_LAMP_EVIDENCE, 0.4 * scores["yellow"]):
        scores["red"] += scores.pop("yellow")
    state = max(scores, key=scores.get)
    if scores[state] < _MIN_LAMP_EVIDENCE:
        return "unknown", 0.0
    # Share of the evidence that agrees, reduced when the glow is faint.
    agreement = scores[state] / sum(scores.values())
    strength = min(1.0, scores[state] / (4 * _MIN_LAMP_EVIDENCE))
    confidence = agreement * (0.5 + 0.5 * strength)
    if confidence < _MIN_LIGHT_CONFIDENCE:
        return "unknown", confidence
    return state, confidence
