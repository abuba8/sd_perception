"""Draws a ``ScenePerception`` on its frame: the HUD.

Drawing only reads the scene; nothing here feeds back into perception. Sizes
scale with the image height, so 640x480 and 1280x720 frames look alike.
"""

from __future__ import annotations

import cv2
import numpy as np

from perception.geometry import CameraModel
from perception.types import (
    CLASS_CAR,
    CLASS_CYCLIST,
    CLASS_PEDESTRIAN,
    CLASS_TRAFFIC_LIGHT,
    CLASS_TRUCK,
    SEG_ROAD,
    BBox,
    ControlCommand,
    EgoLane,
    ScenePerception,
    Track,
)

Colour = tuple[int, int, int]  # BGR

_WHITE: Colour = (240, 240, 240)
_GREY: Colour = (165, 165, 165)
_PANEL: Colour = (28, 24, 22)
_ROAD_TINT: Colour = (150, 110, 40)
_LANE_FILL: Colour = (120, 200, 60)
_LANE_LINE: Colour = (90, 230, 255)
_CENTRE: Colour = (255, 255, 255)
_SIGN: Colour = (230, 100, 230)
_GOOD: Colour = (110, 210, 90)
_WARN: Colour = (60, 180, 255)
_BAD: Colour = (70, 70, 235)
_CLASS_COLOURS: dict[str, Colour] = {
    CLASS_CAR: (255, 170, 60),
    CLASS_TRUCK: (235, 120, 150),
    CLASS_PEDESTRIAN: (80, 110, 255),
    CLASS_CYCLIST: (60, 200, 255),
    CLASS_TRAFFIC_LIGHT: _GREY,
}
_LIGHT_COLOURS: dict[str, Colour] = {
    "red": (60, 60, 240), "yellow": (40, 210, 250), "green": (90, 220, 80), "unknown": _GREY,
}
_MODE_COLOURS: dict[str, Colour] = {
    "cruise": _GOOD, "follow": _GOOD, "stopping": _WARN, "stopped": _WARN,
    "emergency": _BAD, "lost": _BAD,
}
_SOURCE_TEXT = {"lanes": "both lines", "single_lane": "one line", "road": "road edges",
                "memory": "from memory"}
_FONT = cv2.FONT_HERSHEY_DUPLEX


def draw_scene(frame_bgr: np.ndarray, scene: ScenePerception,
               command: ControlCommand | None = None,
               camera: CameraModel | None = None,
               speed_mps: float | None = None, fps: float | None = None) -> np.ndarray:
    """Return a copy of the frame with everything the car knows drawn on it.

    ``camera`` lets the ego lane be projected exactly; without it the lane area
    is drawn only while both boundary lines are visible. ``fps`` defaults to
    the speed implied by the stage timings.
    """
    canvas = _Canvas(frame_bgr.copy())
    _draw_road(canvas, scene)
    _draw_lane(canvas, scene, camera)
    for track in scene.tracks:
        _draw_track(canvas, track)
    if not scene.tracks:  # tracking off: show the raw detections
        for d in scene.detections:
            colour = _CLASS_COLOURS.get(d.class_name, _GREY)
            canvas.brackets(d.bbox, colour)
            canvas.chip(d.bbox, f"{d.class_name} {d.confidence:.2f}", colour)
    for sign in scene.signs:
        canvas.brackets(sign.bbox, _SIGN)
        if sign.label == "Unknown sign":
            continue  # detected but not readable: a frame says enough
        text = f"{sign.speed_limit_kmh} km/h" if sign.speed_limit_kmh else sign.label
        canvas.chip(sign.bbox, _with_distance(text, sign.distance_m), _SIGN)
    for light in scene.traffic_lights:
        colour = _LIGHT_COLOURS.get(light.state, _GREY)
        canvas.brackets(light.bbox, colour)
        canvas.chip(light.bbox, _with_distance(light.state, light.distance_m), colour)

    _draw_status(canvas, scene, fps)
    _draw_birds_eye(canvas, scene)
    if command is not None:
        _draw_command(canvas, command, speed_mps)
    return canvas.image


def _with_distance(text: str, distance_m: float | None) -> str:
    return text if distance_m is None else f"{text} {distance_m:.0f}m"


class _Canvas:
    """An image plus drawing helpers that share one scale."""

    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.height, self.width = image.shape[:2]
        self.scale = max(0.62, self.height / 720.0)
        self.line = max(1, int(round(2 * self.scale)))

    def px(self, value: float) -> int:
        return int(round(value * self.scale))

    def text(self, text: str, x: int, y: int, colour: Colour = _WHITE,
             size: float = 0.55) -> None:
        cv2.putText(self.image, text, (x, y), _FONT, size * self.scale, colour, 1, cv2.LINE_AA)

    def text_size(self, text: str, size: float = 0.55) -> tuple[int, int]:
        (w, h), _ = cv2.getTextSize(text, _FONT, size * self.scale, 1)
        return w, h

    def panel(self, x: int, y: int, w: int, h: int, opacity: float = 0.72) -> None:
        """Dark see-through background; keeps text readable on any scene."""
        x1, y1 = max(0, x), max(0, y)
        region = self.image[y1:min(self.height, y + h), x1:min(self.width, x + w)]
        region[:] = cv2.addWeighted(region, 1 - opacity,
                                    np.full_like(region, _PANEL), opacity, 0)

    def fill(self, mask: np.ndarray, colour: Colour, opacity: float) -> None:
        """Tint the pixels of a boolean mask."""
        tinted = cv2.addWeighted(self.image, 1 - opacity,
                                 np.full_like(self.image, colour), opacity, 0)
        cv2.copyTo(tinted, mask.astype(np.uint8), self.image)

    def brackets(self, bbox: BBox, colour: Colour) -> None:
        """Corner marks: they frame an object without covering it."""
        x1, y1, x2, y2 = bbox
        arm = max(3, int(0.22 * min(x2 - x1, y2 - y1)))
        for x, dx in ((x1, arm), (x2, -arm)):
            for y, dy in ((y1, arm), (y2, -arm)):
                corner = np.array([[x + dx, y], [x, y], [x, y + dy]], np.int32)
                cv2.polylines(self.image, [corner], False, colour, self.line, cv2.LINE_AA)

    def chip(self, bbox: BBox, text: str, colour: Colour, size: float = 0.46) -> None:
        """Small label sitting on top of a box (or inside it at the image edge)."""
        w, h = self.text_size(text, size)
        pad = self.px(4)
        x = int(np.clip(bbox[0], 0, max(0, self.width - w - 2 * pad)))
        y = bbox[1] - h - 2 * pad - 1
        if y < 0:
            y = min(max(bbox[1], 0) + 1, self.height - h - 2 * pad)
        cv2.rectangle(self.image, (x, y), (x + w + 2 * pad, y + h + 2 * pad), colour, -1)
        self.text(text, x + pad, y + h + pad, (20, 20, 20), size)


# ---------------------------------------------------------------------- #
# On the road
# ---------------------------------------------------------------------- #
def _draw_road(canvas: _Canvas, scene: ScenePerception) -> None:
    if scene.segmentation is not None:
        canvas.fill(scene.segmentation.class_map == SEG_ROAD, _ROAD_TINT, 0.22)


def _curve_pixels(ego: EgoLane, offset_m: float, camera: CameraModel) -> np.ndarray:
    """Image points of the line ``offset_m`` left of the lane centre."""
    x = np.linspace(max(2.0, ego.x_min_m), min(ego.x_max_m, 35.0), 40)
    slope = ego.coeffs[1] + 2 * ego.coeffs[2] * x
    norm = np.sqrt(1 + slope ** 2)
    points = np.stack([x - offset_m * slope / norm, ego.y_at(x) + offset_m / norm], axis=1)
    uv = camera.ground_to_pixel(points)
    return np.clip(uv[np.isfinite(uv).all(axis=1)], -10000, 10000)


def _draw_lane(canvas: _Canvas, scene: ScenePerception, camera: CameraModel | None) -> None:
    ego = scene.ego_lane
    left = right = centre = None
    if ego is not None and camera is not None:
        half = ego.width_m / 2
        left, right, centre = (_curve_pixels(ego, o, camera) for o in (half, -half, 0.0))
    elif len(scene.lanes) == 2 and all(len(lane.points) > 1 for lane in scene.lanes):
        left, right = (np.array(lane.points, dtype=float) for lane in scene.lanes)
        n = min(len(left), len(right))
        left, right = left[:n], right[:n]
        centre = (left + right) / 2

    if ego is not None and left is not None and len(left) > 1 and len(right) > 1:
        area = np.zeros((canvas.height, canvas.width), np.uint8)
        cv2.fillPoly(area, [np.vstack([left, right[::-1]]).astype(np.int32)], 1)
        # Colour and strength both say how much to believe the lane.
        colour = {"lanes": _LANE_FILL, "single_lane": _LANE_FILL,
                  "road": _WARN}.get(ego.source, _GREY)
        canvas.fill(area > 0, colour, 0.12 + 0.28 * ego.confidence)
        for a, b in list(zip(centre[:-1], centre[1:]))[::2]:
            cv2.line(canvas.image, tuple(int(v) for v in a), tuple(int(v) for v in b),
                     _CENTRE, canvas.line, cv2.LINE_AA)
    for lane in scene.lanes:
        if len(lane.points) > 1:
            cv2.polylines(canvas.image, [np.array(lane.points, np.int32)], False,
                          _LANE_LINE, canvas.line + 1, cv2.LINE_AA)


def _draw_track(canvas: _Canvas, track: Track) -> None:
    colour = _CLASS_COLOURS.get(track.class_name, _GREY)
    if track.time_since_update > 0:
        colour = tuple(int(0.55 * c + 60) for c in colour)  # predicted, not seen
    canvas.brackets(track.bbox, colour)
    canvas.chip(track.bbox, _with_distance(f"{track.class_name} {track.track_id}",
                                           track.distance_m), colour)


# ---------------------------------------------------------------------- #
# Instruments
# ---------------------------------------------------------------------- #
def _draw_status(canvas: _Canvas, scene: ScenePerception, fps: float | None) -> None:
    ego = scene.ego_lane
    if fps is None and scene.timings is not None:
        fps = scene.timings.fps
    lines = [(f"{fps:.1f} fps", _WHITE)] if fps is not None else []
    if ego is None:
        lines.append(("no lane", _BAD))
    else:
        colour = _GOOD if ego.confidence > 0.6 else _WARN
        lines.append((f"{_SOURCE_TEXT.get(ego.source, ego.source)} {ego.confidence:.2f}", colour))
        side = "left" if ego.coeffs[0] < 0 else "right"  # centre is right of us: we are left
        lines.append((f"{abs(ego.coeffs[0]):.2f} m {side} of centre", _WHITE))
    ahead = scene.free_space.distance_ahead_m if scene.free_space else None
    if ahead is not None:
        lines.append((f"clear {ahead:.0f} m", _WHITE))

    margin, step = canvas.px(12), canvas.px(22)
    width = max(canvas.text_size(t, 0.5)[0] for t, _ in lines) + 2 * margin
    canvas.panel(margin, margin, width, step * len(lines) + margin)
    for i, (text, colour) in enumerate(lines):
        canvas.text(text, 2 * margin, margin + step * (i + 1), colour, 0.5)


def _draw_birds_eye(canvas: _Canvas, scene: ScenePerception) -> None:
    """Map seen from above: lane, tracks, and us at the bottom.

    It sits bottom right: signs stand at the top right, and must stay visible.
    """
    margin = canvas.px(12)
    w, h = canvas.px(170), canvas.px(250)
    left, top = canvas.width - w - margin, canvas.height - h - margin
    canvas.panel(left, top, w, h, 0.8)
    view = canvas.image[top:top + h, left:left + w]
    x_far, y_side = 50.0, 9.0
    ground_row = h - canvas.px(22)

    def to_view(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        column = w / 2 - np.asarray(y) * (w / 2) / y_side
        row = ground_row - np.asarray(x) * (ground_row - 4) / x_far
        return np.stack([column, row], axis=-1).round().astype(np.int32)

    for distance in (10, 20, 30, 40):
        row = int(to_view(distance, 0.0)[1])
        cv2.line(view, (0, row), (w, row), (62, 56, 52), 1)
        cv2.putText(view, str(distance), (3, row - 2), _FONT, 0.32 * canvas.scale + 0.05,
                    (120, 120, 120), 1, cv2.LINE_AA)

    ego = scene.ego_lane
    if ego is not None:
        x = np.linspace(0.0, min(ego.x_max_m, x_far), 25)
        y, half = ego.y_at(x), ego.width_m / 2
        area = np.vstack([to_view(x, y + half), to_view(x, y - half)[::-1]])
        shade = view.copy()
        cv2.fillPoly(shade, [area], _LANE_FILL)
        cv2.addWeighted(shade, 0.35, view, 0.65, 0, dst=view)
        for offset in (half, -half):
            cv2.polylines(view, [to_view(x, y + offset)], False, _LANE_LINE, 1, cv2.LINE_AA)

    for track in scene.tracks:
        if track.distance_m is None or track.lateral_m is None or track.distance_m > x_far:
            continue
        colour = _CLASS_COLOURS.get(track.class_name, _GREY)
        half_w, length = {CLASS_CAR: (0.9, 4.2), CLASS_TRUCK: (1.25, 8.0)}.get(
            track.class_name, (0.45, 1.2))
        a = to_view(track.distance_m + length, track.lateral_m + half_w)
        b = to_view(track.distance_m, track.lateral_m - half_w)
        cv2.rectangle(view, tuple(map(int, a)), tuple(map(int, b)), colour, -1)

    car = to_view(np.array([-1.5, -1.5, 1.8]), np.array([1.0, -1.0, 0.0]))
    cv2.fillPoly(view, [car], _WHITE, cv2.LINE_AA)


def _draw_command(canvas: _Canvas, command: ControlCommand, speed_mps: float | None) -> None:
    margin, w = canvas.px(12), canvas.px(300)
    h = canvas.px(124 if command.reason else 98)
    x0, y0 = margin, canvas.height - h - margin
    canvas.panel(x0, y0, w, h, 0.78)
    x, right = x0 + margin, x0 + w - margin

    canvas.text(command.mode.upper(), x, y0 + canvas.px(24),
                _MODE_COLOURS.get(command.mode, _WHITE), 0.62)
    target = f"target {command.target_speed_mps * 3.6:.0f} km/h"
    if speed_mps is not None:
        target = f"{speed_mps * 3.6:.0f} / {command.target_speed_mps * 3.6:.0f} km/h"
    canvas.text(target, right - canvas.text_size(target, 0.5)[0], y0 + canvas.px(23), _WHITE, 0.5)

    bar_left = x + canvas.px(70)
    bar_h = canvas.px(9)

    def bar(row: int, name: str, start: float, end: float, colour: Colour) -> None:
        """A 0..1 track with the part between start and end filled."""
        y = y0 + canvas.px(row)
        canvas.text(name, x, y + bar_h, _GREY, 0.45)
        span = right - bar_left
        cv2.rectangle(canvas.image, (bar_left, y), (right, y + bar_h), (70, 64, 60), -1)
        a, b = sorted((start, end))
        if b > a:
            cv2.rectangle(canvas.image, (bar_left + int(a * span), y),
                          (bar_left + int(b * span), y + bar_h), colour, -1)

    # steer +1 means left, so the filled part grows to the left of the middle.
    bar(38, "steer", 0.5, 0.5 - 0.5 * float(np.clip(command.steer, -1, 1)), _LANE_LINE)
    middle = (bar_left + right) // 2
    cv2.line(canvas.image, (middle, y0 + canvas.px(35)), (middle, y0 + canvas.px(50)), _WHITE, 1)
    bar(58, "throttle", 0.0, float(np.clip(command.throttle, 0, 1)), _GOOD)
    bar(78, "brake", 0.0, float(np.clip(command.brake, 0, 1)), _BAD)

    reason = command.reason
    while reason and canvas.text_size(reason, 0.46)[0] > w - 2 * margin:
        reason = reason[:-1]
    canvas.text(reason, x, y0 + canvas.px(114), _WHITE, 0.46)
