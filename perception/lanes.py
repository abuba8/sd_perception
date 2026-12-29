"""From lane paint in an image to the lane we are driving in, in metres.

Two estimators with the same output (boundary lines + ``EgoLane``):

``LearnedLaneEstimator``
    Uses the segmentation network's lane-probability map. This is what the
    pipeline drives with.
``ClassicalLaneDetector``
    Canny edges + Hough lines, no learning. Kept as the teaching baseline: easy
    to follow, and easy to see fail on curves, shadows and worn paint.

The fitting itself lives in ``lane_fit.py``.
"""

from __future__ import annotations

import cv2
import numpy as np

from perception.geometry import CameraModel
from perception.lane_fit import (
    LaneConfig,
    LaneFit,
    PitchTracker,
    RoadPoints,
    ShapePrior,
    choose_ego_pair,
    extract_lane_points,
    find_lines,
    fit_lane,
    lane_polyline,
    parallel_curve,
    sample_rows,
    vote_shape,
)
from perception.types import (
    SEG_LANE,
    SEG_MOVABLE,
    SEG_ROAD,
    EgoLane,
    Lane,
    SegmentationResult,
)

# ---------------------------------------------------------------------- #
# The estimator that drives the car
# ---------------------------------------------------------------------- #
# 0 first, so that ties and "no evidence yet" keep the nominal pitch.
_PITCH_GRID_RAD = np.deg2rad([0.0, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0, -4.0, 4.0])
_PITCH_SEARCH_FRAMES = 10


class LearnedLaneEstimator:
    """Ego lane from the segmentation network. Keeps state between frames."""

    def __init__(self, camera: CameraModel, config: LaneConfig | None = None,
                 auto_pitch: bool = False) -> None:
        self.config = config or LaneConfig()
        self._nominal_camera = camera
        self._auto_pitch = auto_pitch
        # An unknown mounting angle makes the lane widen far more than nodding does.
        self._growth_sigma = 0.06 if auto_pitch else 0.01
        self.reset()

    def reset(self) -> None:
        """Forget everything, e.g. at the start of a new video."""
        self.camera = self._nominal_camera
        self._pitch = PitchTracker(self.camera)
        self._ego: EgoLane | None = None       # last lane backed by evidence
        self._width = self.config.default_width_m
        self._seen_at = -np.inf                # when self._ego was measured
        self._last_time: float | None = None
        self._jumps = 0
        # Coarse pitch search over the first frames with paint (auto_pitch only).
        self._pitch_votes = np.zeros(len(_PITCH_GRID_RAD))
        self._searching = _PITCH_SEARCH_FRAMES if self._auto_pitch else 0

    # -- public -------------------------------------------------------- #
    def estimate(self, segmentation: SegmentationResult,
                 timestamp_s: float) -> tuple[list[Lane], EgoLane | None]:
        """Boundaries actually seen in this frame, and the ego lane.

        ``EgoLane.source`` says what the answer rests on: "lanes" (both lines),
        "single_lane", "road" (edges of the asphalt) or "memory" (nothing seen
        now; recent answer with decayed confidence). ``None`` means unknown.
        """
        height, width = segmentation.lane_prob.shape[:2]
        if (width, height) != (self.camera.width, self.camera.height):
            raise ValueError(f"segmentation is {width}x{height}, camera is "
                             f"{self.camera.width}x{self.camera.height}")
        dt = 0.1 if self._last_time is None else max(1e-3, timestamp_s - self._last_time)
        self._last_time = timestamp_s

        if self._searching:
            self._search_pitch(segmentation.lane_prob)
        measured, fit = self._from_paint(segmentation.lane_prob)
        if self._auto_pitch and measured is not None and measured.source == "lanes" \
                and min(fit.support_left, fit.support_right) > 2.5 and fit.x_max > 14.0:
            self._pitch.update(fit.divergence, dt)
            self.camera = self._nominal_camera.with_pitch(self._pitch.pitch_rad)
        if measured is None:
            measured = self._from_road(segmentation.class_map)

        ego = self._track(measured, timestamp_s, dt)
        lanes = self._boundaries(fit) if ego is not None and ego is self._ego and fit else []
        return lanes, ego

    def recall(self, timestamp_s: float) -> EgoLane | None:
        """The lane for a frame that was not segmented: recent, but fading."""
        return self._memory(timestamp_s)

    def _search_pitch(self, lane_prob: np.ndarray) -> None:
        """Pick the pitch under which the paint looks most like a lane.

        ``PitchTracker`` follows small errors, but several degrees off the lines
        fan out so much that no lane is found and it never starts.
        """
        nominal = self._nominal_camera
        scores = np.zeros(len(_PITCH_GRID_RAD))
        for i, delta in enumerate(_PITCH_GRID_RAD):
            self.camera = nominal.with_pitch(nominal.pitch_rad + delta)
            measured, fit = self._from_paint(lane_prob)
            # A kerb and a shadow can pose as a lane; only clear lanes may vote.
            if measured is not None and measured.source == "lanes" and measured.confidence > 0.5:
                spread = fit.divergence * nominal.height_m  # leftover pitch error
                scores[i] = measured.confidence * np.exp(-(spread / 0.015) ** 2)
        if scores.max() > 0:
            self._pitch_votes += scores
            self._searching -= 1
        best = _PITCH_GRID_RAD[int(np.argmax(self._pitch_votes))]
        self._pitch.pitch_rad = nominal.pitch_rad + float(best)
        self.camera = nominal.with_pitch(self._pitch.pitch_rad)

    # -- measurement ---------------------------------------------------- #
    def _recent(self) -> EgoLane | None:
        """Last measured lane, if fresh enough to guide this frame."""
        if self._ego is None or self._last_time - self._seen_at > self.config.memory_s:
            return None
        return self._ego

    def _from_paint(self, lane_prob: np.ndarray) -> tuple[EgoLane | None, LaneFit | None]:
        cfg = self.config
        points = extract_lane_points(lane_prob, self.camera, cfg)
        if points.weight.sum() < cfg.min_support_m:
            return None, None
        recent = self._recent()
        shape = vote_shape(points, cfg, recent.coeffs[1:] if recent else None)
        choice = choose_ego_pair(find_lines(points, shape, cfg), self._width,
                                 recent.coeffs[0] if recent else None, cfg)
        if choice is None:
            return None, None

        both = choice.left is not None and choice.right is not None
        # Two visible lines measure the width; one line has to assume it.
        fit = fit_lane(points, (choice.centre, *shape),
                       width=choice.width if both else self._width,
                       width_sigma=0.3 if both else 0.02,
                       prior=ShapePrior.from_recent(recent.coeffs if recent else None),
                       use_left=choice.left is not None,
                       use_right=choice.right is not None,
                       growth_sigma=self._growth_sigma if both else 0.002)
        if fit is None or not cfg.min_width_m <= fit.width <= cfg.max_width_m:
            return None, None
        confidence = self._paint_confidence(fit, both)
        if confidence < cfg.min_confidence:
            return None, None
        return EgoLane(coeffs=fit.coeffs, width_m=fit.width, confidence=confidence,
                       x_min_m=fit.x_min, x_max_m=fit.x_max,
                       source="lanes" if both else "single_lane"), fit

    def _paint_confidence(self, fit: LaneFit, both: bool) -> float:
        """0..1 from the amount of paint, how well it fits, and its reach."""
        full = self.config.full_support_m
        left = min(1.0, fit.support_left / full)
        right = min(1.0, fit.support_right / full)
        # One good line fixes the shape, so weight the better side more.
        evidence = (0.65 * max(left, right) + 0.35 * min(left, right)) if both \
            else 0.6 * max(left, right)
        neatness = float(np.exp(-(fit.rms_m / 0.30) ** 2))
        reach = min(1.0, 0.3 + (fit.x_max - fit.x_min) / 12.0)
        return evidence * neatness * reach

    def _from_road(self, class_map: np.ndarray) -> EgoLane | None:
        """No usable paint: place the lane relative to the edges of the road.

        On a road about one lane wide drive in the middle, on a wider one keep
        half a lane from the kerb on our side.
        """
        cfg = self.config
        rows, row_x, metres_per_px = sample_rows(self.camera, cfg)
        if len(rows) < 2:
            return None
        near = row_x <= 25.0
        rows, row_x, metres_per_px = rows[near], row_x[near], metres_per_px[near]
        # Cars stand on the road; without them a queue would look like a kerb.
        road = np.isin(class_map[rows], (SEG_ROAD, SEG_LANE, SEG_MOVABLE))
        recent = self._recent()
        guess = recent.y_at(row_x) if recent else np.zeros_like(row_x)
        seed = np.round(self.camera.cx - guess / metres_per_px).astype(int)
        last = self.camera.width - 1

        kerb_x, kerb_y, widths = [], [], []
        our_side = -1.0 if cfg.drive_on_right else 1.0
        for i, column in enumerate(np.clip(seed, 0, last)):
            if not road[i, column]:
                continue
            blocked = np.nonzero(~road[i])[0]
            lefts, rights = blocked[blocked < column], blocked[blocked > column]
            u_left = lefts[-1] if len(lefts) else None
            u_right = rights[0] if len(rights) else None
            if u_left is not None and u_right is not None:
                widths.append((u_right - u_left) * metres_per_px[i])
            kerb = u_right if cfg.drive_on_right else u_left
            if kerb is not None:
                kerb_x.append(row_x[i])
                kerb_y.append(-(kerb - self.camera.cx) * metres_per_px[i])
        if len(kerb_x) < 8 or np.ptp(kerb_x) < 5.0:
            return None

        lane_width = self._width
        if widths and np.median(widths) < 1.5 * lane_width:
            lane_width = float(np.median(widths))
        else:
            kerb_y = [y - our_side * cfg.shoulder_m for y in kerb_y]
        if lane_width < 2.0:
            return None
        x, y = np.array(kerb_x), np.array(kerb_y)
        kerb = RoadPoints(x, y, np.minimum(np.abs(np.gradient(x)), 1.0))
        near_kerb = y[x < x.min() + 4.0]
        start = (float(np.median(near_kerb)) - our_side * lane_width / 2, 0.0, 0.0)
        if recent:
            start = (start[0], recent.coeffs[1], recent.coeffs[2])
        fit = fit_lane(kerb, start, width=lane_width, width_sigma=0.02,
                       prior=ShapePrior.from_recent(recent.coeffs if recent else None),
                       use_left=our_side > 0, use_right=our_side < 0)
        if fit is None or abs(fit.coeffs[0]) > lane_width:
            return None
        explained = (fit.support_left + fit.support_right) / kerb.weight.sum()
        confidence = 0.4 * explained * float(np.exp(-(fit.rms_m / 0.4) ** 2))
        if confidence < cfg.min_confidence:
            return None
        return EgoLane(coeffs=fit.coeffs, width_m=lane_width, confidence=confidence,
                       x_min_m=fit.x_min, x_max_m=fit.x_max, source="road")

    # -- time ----------------------------------------------------------- #
    def _track(self, measured: EgoLane | None, now: float, dt: float) -> EgoLane | None:
        cfg = self.config
        recent = self._recent()
        if measured is None:
            return self._memory(now)
        if recent is None:
            return self._accept(measured, now)

        # Jump test 5 m ahead, where every source has support.
        jump = abs(measured.y_at(5.0) - recent.y_at(5.0))
        lane_change = abs(jump - self._width) < 0.6
        if jump > cfg.jump_m and not lane_change:
            self._jumps += 1
            if self._jumps < cfg.jump_frames:
                return self._memory(now)
            return self._accept(measured, now)  # it insists: believe it
        if lane_change:
            return self._accept(measured, now)

        self._jumps = 0
        blend = 1.0 - np.exp(-dt / cfg.smoothing_tau_s)
        # Weak evidence moves the estimate less than strong evidence.
        blend *= min(1.0, 0.4 + measured.confidence)
        coeffs = tuple(float(old + blend * (new - old))
                       for old, new in zip(recent.coeffs, measured.coeffs))
        if measured.source == "lanes":
            step = 1.0 - np.exp(-dt / cfg.width_tau_s)
            self._width += step * (measured.width_m - self._width)
        measured.coeffs = coeffs
        self._ego, self._seen_at = measured, now
        return measured

    def _accept(self, measured: EgoLane, now: float) -> EgoLane:
        """Start afresh from this measurement, without smoothing."""
        self._jumps = 0
        if measured.source == "lanes":
            self._width = measured.width_m
        self._ego, self._seen_at = measured, now
        return measured

    def _memory(self, now: float) -> EgoLane | None:
        """The last measured lane, clearly labelled and fading; then nothing."""
        cfg = self.config
        age = max(0.0, now - self._seen_at)  # never negative, or confidence would grow
        if self._ego is None or age > cfg.memory_s:
            return None
        confidence = self._ego.confidence * float(np.exp(-age / cfg.memory_tau_s))
        if confidence < cfg.min_confidence / 2:
            return None
        return EgoLane(coeffs=self._ego.coeffs, width_m=self._ego.width_m,
                       confidence=confidence, x_min_m=self._ego.x_min_m,
                       x_max_m=self._ego.x_max_m, source="memory")

    # -- output ---------------------------------------------------------- #
    def _boundaries(self, fit: LaneFit) -> list[Lane]:
        """Lane lines with paint behind them, drawn from the smoothed lane."""
        lanes = []
        for side, sign, support in (("left", 1.0, fit.support_left),
                                    ("right", -1.0, fit.support_right)):
            if support < 1.0:
                continue
            coeffs = parallel_curve(self._ego.coeffs, sign * self._ego.width_m / 2,
                                    fit.x_min, fit.x_max)
            points = lane_polyline(coeffs, self.camera, fit.x_min, fit.x_max)
            lanes.append(Lane(points=points, side=side, coeffs=coeffs,
                              confidence=min(1.0, support / self.config.full_support_m)))
        return lanes


# ---------------------------------------------------------------------- #
# Teaching baseline
# ---------------------------------------------------------------------- #
class ClassicalLaneDetector:
    """OpenCV Hough-based lane-line detector.

    Grey image -> blur -> Canny edges -> keep a strip of road -> Hough segments
    -> split by slope into left and right -> average each side into one
    straight line. Stateless, one frame at a time.
    """

    def __init__(
        self,
        camera: CameraModel,
        canny_low: int = 60,
        canny_high: int = 150,
        hough_threshold: int = 40,
        min_line_len: int = 40,
        max_line_gap: int = 120,
        roi_far_m: float = 25.0,
        roi_half_width_m: float = 3.2,
        min_abs_slope: float = 0.35,
    ) -> None:
        self.camera = camera
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_threshold = hough_threshold
        self.min_line_len = min_line_len
        self.max_line_gap = max_line_gap
        self.roi_far_m = roi_far_m
        self.roi_half_width_m = roi_half_width_m
        self.min_abs_slope = min_abs_slope

    def find_segments(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Hough segments (N, 4) as x1 y1 x2 y2 on the road ahead."""
        grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(grey, (5, 5), 0), self.canny_low, self.canny_high)
        # The usual hand-tuned trapezoid, but derived from the camera: a strip of
        # road in front of the car. It then fits any camera without re-tuning.
        side, far = self.roi_half_width_m, self.roi_far_m
        strip = np.array([[2.0, side], [far, side], [far, -side], [2.0, -side]])
        region = np.zeros_like(edges)
        cv2.fillPoly(region, [self.camera.ground_to_pixel(strip).astype(np.int32)], 255)
        segments = cv2.HoughLinesP(edges & region, 1, np.pi / 180, self.hough_threshold,
                                   minLineLength=self.min_line_len,
                                   maxLineGap=self.max_line_gap)
        if segments is None:
            return np.empty((0, 4))
        return segments.reshape(-1, 4).astype(float)

    def detect(self, frame_bgr: np.ndarray) -> list[Lane]:
        """At most one straight left and one straight right boundary."""
        segments = self.find_segments(frame_bgr)
        run = segments[:, 2] - segments[:, 0]
        rise = segments[:, 3] - segments[:, 1]
        slope = rise / np.where(np.abs(run) < 1e-6, 1e-6, run)
        middle = (segments[:, 0] + segments[:, 2]) / 2
        # y grows downwards, so the left lane line has a negative slope.
        is_left = (slope < -self.min_abs_slope) & (middle < self.camera.cx)
        is_right = (slope > self.min_abs_slope) & (middle > self.camera.cx)
        lanes = [self._average(segments[mask], side)
                 for mask, side in ((is_left, "left"), (is_right, "right"))]
        return [lane for lane in lanes if lane is not None]

    def _average(self, segments: np.ndarray, side: str) -> Lane | None:
        """Length-weighted mean line x = k*v + m, then its ground projection."""
        if len(segments) == 0:
            return None
        x1, y1, x2, y2 = segments.T
        length = np.hypot(x2 - x1, y2 - y1)
        k = np.average((x2 - x1) / (y2 - y1), weights=length)
        m = np.average((x1 + x2) / 2 - k * (y1 + y2) / 2, weights=length)
        bottom = self.camera.height - 1
        top = self.camera.ground_to_pixel(np.array([[self.roi_far_m, 0.0]]))[0, 1]
        rows = np.linspace(bottom, top, 10)
        pixels = np.stack([k * rows + m, rows], axis=1)
        ground = self.camera.pixel_to_ground(pixels)
        # A straight image line is a straight road line: two points define it.
        near, far = ground[0], ground[-1]
        c1 = (far[1] - near[1]) / (far[0] - near[0])
        coeffs = (float(near[1] - c1 * near[0]), float(c1), 0.0)
        points = [(int(round(u)), int(round(v))) for u, v in pixels
                  if 0 <= u < self.camera.width]
        confidence = min(1.0, float(length.sum()) / self.camera.height)
        return Lane(points=points, side=side, confidence=confidence, coeffs=coeffs)

    def estimate(self, frame_bgr: np.ndarray) -> tuple[list[Lane], EgoLane | None]:
        """Boundaries, plus the ego lane when both are present and plausible."""
        lanes = self.detect(frame_bgr)
        if len(lanes) != 2:
            return lanes, None
        left, right = lanes
        width = left.coeffs[0] - right.coeffs[0]
        if not 2.5 <= width <= 5.0:
            return lanes, None
        centre = tuple((a + b) / 2 for a, b in zip(left.coeffs, right.coeffs))
        ego = EgoLane(coeffs=centre, width_m=width, x_max_m=25.0, source="lanes",
                      confidence=0.8 * min(left.confidence, right.confidence))
        return lanes, ego
