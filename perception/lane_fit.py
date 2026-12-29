"""Fitting a lane to a lane-probability map: the maths behind ``lanes.py``.

The steps, each one function below:

1. *Points.* Walk over image rows that are 25 cm apart on the road, cut each
   into runs of lane pixels, and project each run's centre to metres. Runs too
   wide to be a lane line (stop lines) and zebra-like rows are dropped here.
2. *Vote.* Lane lines on a road share one shape. For many candidate shapes
   (heading, curvature) measure each point's sideways distance to the shape and
   histogram the distances. The right shape piles every line into a sharp peak,
   the wrong one smears it. This is a Hough transform for parallel curves; dashes,
   gaps and stray paint only add a little noise to the histogram.
3. *Pair.* Pick the two peaks that best form a lane around the car. If only one
   line is there, the known lane width supplies the other.
4. *Fit.* One robust least-squares fit of centreline and width to both lines
   together (see ``fit_lane``).
5. *Time.* (in ``LearnedLaneEstimator``) Smooth, reject jumps, and coast for a
   moment through gaps with a confidence that visibly decays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perception.geometry import CameraModel

Coeffs = tuple[float, float, float]


@dataclass(frozen=True)
class LaneConfig:
    """Tuning of the learned estimator. Lengths in metres, times in seconds."""

    prob_threshold: float = 0.5
    x_min_m: float = 3.0
    x_max_m: float = 40.0
    y_max_m: float = 9.0
    row_step_m: float = 0.25

    # What counts as lane paint.
    max_line_width_m: float = 0.6
    zebra_min_bars: int = 4
    zebra_max_bar_m: float = 1.2
    zebra_max_spacing_m: float = 1.7

    # Candidate shapes for the vote: |heading| and |c2| limits.
    max_heading: float = 0.4
    max_c2: float = 0.04

    # Lane geometry.
    default_width_m: float = 3.6
    min_width_m: float = 2.5
    max_width_m: float = 4.8
    drive_on_right: bool = True
    shoulder_m: float = 0.2      # asphalt between lane edge and kerb, if unpainted

    # Evidence. "Support" is metres of paint seen along a line. A dashed line
    # shows about 3 m in every 9-12 m, hence the modest numbers.
    min_support_m: float = 2.0
    full_support_m: float = 7.0

    # Temporal behaviour.
    smoothing_tau_s: float = 0.10
    width_tau_s: float = 1.5
    jump_m: float = 0.8
    jump_frames: int = 3
    memory_s: float = 1.2
    memory_tau_s: float = 0.7
    min_confidence: float = 0.1


# ---------------------------------------------------------------------- #
# Step 1: pixels -> points on the road
# ---------------------------------------------------------------------- #
@dataclass
class RoadPoints:
    """Points on the road with how many metres of road each one stands for."""

    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray

    def __len__(self) -> int:
        return len(self.x)


def sample_rows(camera: CameraModel,
                config: LaneConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image rows evenly spaced on the *road*, their x, and metres per pixel there.

    Perspective packs the far road into few rows: taking every row would give
    the nearest five metres most of the votes.
    """
    wanted = np.arange(config.x_min_m, config.x_max_m, config.row_step_m)
    ground = np.stack([wanted, np.zeros_like(wanted)], axis=1)
    rows = np.round(camera.ground_to_pixel(ground)[:, 1])
    rows = np.unique(rows[(rows >= 0) & (rows < camera.height)]).astype(int)
    rows = rows[::-1]  # near -> far
    # One pixel left of the centre column: its y is the width of a pixel.
    beside_centre = np.stack([np.full(len(rows), camera.cx - 1.0), rows], axis=1)
    x, metres_per_px = camera.pixel_to_ground(beside_centre).T
    return rows, x, metres_per_px


def extract_lane_points(lane_prob: np.ndarray, camera: CameraModel,
                        config: LaneConfig) -> RoadPoints:
    """Centres of lane-paint runs, projected to the road."""
    rows, row_x, metres_per_px = sample_rows(camera, config)
    if len(rows) < 2:
        return RoadPoints(np.empty(0), np.empty(0), np.empty(0))
    prob = lane_prob[rows]
    mask = prob >= config.prob_threshold

    # Run-length encode every row at once: +1 where a run starts, -1 after it ends.
    edges = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    row_idx, start = np.nonzero(edges == 1)
    _, end = np.nonzero(edges == -1)
    if len(row_idx) == 0:
        return RoadPoints(np.empty(0), np.empty(0), np.empty(0))

    # Probability-weighted centre of each run: finer than a pixel.
    masked = np.where(mask, prob, 0.0).astype(np.float64)
    columns = np.arange(prob.shape[1])
    mass = np.pad(np.cumsum(masked, axis=1), ((0, 0), (1, 0)))
    moment = np.pad(np.cumsum(masked * columns, axis=1), ((0, 0), (1, 0)))
    run_mass = mass[row_idx, end] - mass[row_idx, start]
    centre_u = (moment[row_idx, end] - moment[row_idx, start]) / run_mass

    x = row_x[row_idx]
    y = -(centre_u - camera.cx) * metres_per_px[row_idx]
    width = (end - start) * metres_per_px[row_idx]
    # Networks draw far lines a couple of pixels too fat; allow for that.
    limit = config.max_line_width_m + 3.0 * metres_per_px[row_idx]
    keep = (width <= limit) & (np.abs(y) <= config.y_max_m)
    # Judged before the width limit: zebra bars are often wider than lane lines.
    bars = (width <= config.zebra_max_bar_m) & (np.abs(y) <= config.y_max_m)
    keep &= ~_zebra_runs(row_idx, y, bars, config)

    spacing = np.minimum(np.abs(np.gradient(row_x)), 1.0)
    weight = spacing[row_idx] * (run_mass / (end - start))
    return RoadPoints(x[keep], y[keep], weight[keep])


def _zebra_runs(row_idx: np.ndarray, y: np.ndarray, valid: np.ndarray,
                config: LaneConfig) -> np.ndarray:
    """Runs in rows that cut a zebra crossing: many bars, close together."""
    zebra = np.zeros(len(row_idx), dtype=bool)
    rows, counts = np.unique(row_idx[valid], return_counts=True)
    for row in rows[counts >= config.zebra_min_bars]:
        members = (row_idx == row) & valid
        spacing = np.abs(np.diff(np.sort(y[members])))
        if np.median(spacing) < config.zebra_max_spacing_m:
            zebra |= members
    return zebra


# ---------------------------------------------------------------------- #
# Step 2: vote for the common shape
# ---------------------------------------------------------------------- #
_BIN_M = 0.15


def _offsets_from_shape(points: RoadPoints, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Sideways distance of each point to the curve y = c1 x + c2 x^2.

    The vertical gap (y - f(x)) overstates the distance to a sloping curve;
    multiplying by cos(slope angle) turns it into the perpendicular distance
    (exact for a line, first-order for a curve). Without it the two sides of a
    tight bend would not look parallel.
    """
    slope = c1 + 2.0 * c2 * points.x
    return (points.y - (c1 + c2 * points.x) * points.x) / np.sqrt(1.0 + slope ** 2)


def vote_shape(points: RoadPoints, config: LaneConfig,
               previous: tuple[float, float] | None = None) -> tuple[float, float]:
    """The (c1, c2) under which the points fall into the sharpest lines."""
    grid_c1 = np.linspace(-config.max_heading, config.max_heading, 21)
    grid_c2 = np.linspace(-config.max_c2, config.max_c2, 41)
    c1, c2 = (g.reshape(-1, 1) for g in np.meshgrid(grid_c1, grid_c2, indexing="ij"))

    offsets = _offsets_from_shape(points, c1, c2)
    bins = int(np.ceil(2 * config.y_max_m / _BIN_M))
    index = np.floor((offsets + config.y_max_m) / _BIN_M).astype(int)
    inside = (index >= 0) & (index < bins)
    # Far points are less certain and move most with a small shape error.
    weight = points.weight / (1.0 + points.x / 15.0)
    flat = index + bins * np.arange(len(c1)).reshape(-1, 1)
    histogram = np.bincount(flat[inside], minlength=bins * len(c1),
                            weights=np.broadcast_to(weight, index.shape)[inside])
    histogram = histogram.reshape(len(c1), bins)
    smooth = histogram.copy()
    smooth[:, 1:] += 0.5 * histogram[:, :-1]
    smooth[:, :-1] += 0.5 * histogram[:, 1:]
    # Sum of squares rewards few tall peaks over many small ones.
    score = np.sum(smooth ** 2, axis=1)

    # Ties (a single short dash fits many shapes) go to the gentlest curve, or
    # to the shape we were just driving on.
    if previous is None:
        ref_c1, ref_c2, spread_c1, spread_c2 = 0.0, 0.0, 0.6, 0.05
    else:
        (ref_c1, ref_c2), spread_c1, spread_c2 = previous, 0.2, 0.015
    penalty = ((c1 - ref_c1) / spread_c1) ** 2 + ((c2 - ref_c2) / spread_c2) ** 2
    best = int(np.argmax(score * np.exp(-penalty.ravel())))
    return float(c1[best, 0]), float(c2[best, 0])


@dataclass(frozen=True)
class LaneLine:
    """A histogram peak: a line at ``offset`` metres with ``support`` metres."""

    offset: float
    support: float


def find_lines(points: RoadPoints, shape: tuple[float, float],
               config: LaneConfig) -> list[LaneLine]:
    """Peaks of the offset histogram for the winning shape."""
    offsets = _offsets_from_shape(points, np.float64(shape[0]), np.float64(shape[1]))
    centres = np.arange(-config.y_max_m, config.y_max_m, 0.05)
    gap = np.abs(centres[:, None] - offsets[None, :])
    density = np.where(gap < 0.35, 1.0 - gap / 0.35, 0.0) @ points.weight
    lines: list[LaneLine] = []
    while True:
        peak = int(np.argmax(density))
        near = np.abs(offsets - centres[peak]) < 0.35
        support = float(points.weight[near].sum())
        if density[peak] <= 0 or support < config.min_support_m:
            return lines
        offset = float(np.average(offsets[near], weights=points.weight[near]))
        lines.append(LaneLine(offset, support))
        # Double lines are one boundary: silence everything within 0.8 m.
        density[np.abs(centres - centres[peak]) < 0.8] = 0.0


# ---------------------------------------------------------------------- #
# Step 3: which lines are ours
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class LaneChoice:
    left: LaneLine | None
    right: LaneLine | None
    centre: float
    width: float


def choose_ego_pair(lines: list[LaneLine], width: float, previous_centre: float | None,
                    config: LaneConfig) -> LaneChoice | None:
    """The best lane around the car, from pairs of lines and from single lines.

    The score is the evidence minus how odd the lane would be: an unusual
    width, or a centre far from where the lane was a moment ago.
    """
    expected = 0.0 if previous_centre is None else previous_centre
    best: tuple[float, LaneChoice] | None = None

    def consider(choice: LaneChoice, evidence: float) -> None:
        nonlocal best
        if abs(choice.centre) > choice.width / 2 + 0.5:
            return  # the car would not be inside this lane
        score = (evidence - abs(choice.width - width)
                 - abs(choice.centre - expected) / 1.5)
        if best is None or score > best[0]:
            best = (score, choice)

    def strength(line: LaneLine) -> float:
        return min(1.0, line.support / config.full_support_m)

    for left in lines:
        for right in lines:
            gap = left.offset - right.offset
            if config.min_width_m <= gap <= config.max_width_m:
                consider(LaneChoice(left, right, (left.offset + right.offset) / 2, gap),
                         0.6 + strength(left) + strength(right))
    for line in lines:
        consider(LaneChoice(line, None, line.offset - width / 2, width), strength(line))
        consider(LaneChoice(None, line, line.offset + width / 2, width), strength(line))
    return best[1] if best else None


# ---------------------------------------------------------------------- #
# Step 4: robust joint fit
# ---------------------------------------------------------------------- #
@dataclass
class LaneFit:
    coeffs: Coeffs
    width: float
    rms_m: float
    x_min: float
    x_max: float
    support_left: float
    support_right: float
    # Relative widening of the lane per metre ahead: a pitch error (see PitchTracker).
    divergence: float


def _point_sigma(x: np.ndarray, c2: float) -> np.ndarray:
    """Expected sideways error of a point, in metres.

    Paint width, plus pixels that grow with distance, plus ``_model_error``.
    """
    return 0.06 + 0.008 * x + _model_error(x, c2)


def _model_error(x: np.ndarray, c2: float) -> np.ndarray:
    """How far a parabola strays from the circular arc it stands in for.

    The arc's next Taylor term is k^3 x^4 / 8 with curvature k = 2 c2; a
    least-squares parabola absorbs most of it, about an eighth is left. Nothing
    on a motorway, but at R = 15 m it reaches 0.25 m only 15 m ahead. Counting
    it as uncertainty makes tight bends fit well near the car, where steering
    looks, instead of badly everywhere.
    """
    return np.abs(2.0 * c2) ** 3 * x ** 4 / 64.0


_MAX_MODEL_ERROR_M = 0.25


@dataclass(frozen=True)
class ShapePrior:
    """What we believe about heading and curvature before looking at the paint."""

    c1: float
    c1_sigma: float
    c2: float
    c2_sigma: float

    @classmethod
    def from_recent(cls, coeffs: Coeffs | None) -> "ShapePrior":
        """Loose around "straight ahead", or tighter around the last lane.

        The sigmas are what a car can change between two frames. Several metres
        of paint outweigh them easily; a lone dash, which fixes the position but
        hardly the shape, does not.
        """
        if coeffs is None:
            return cls(0.0, 0.5, 0.0, 0.01)
        return cls(coeffs[1], 0.08, coeffs[2], 0.003)


def fit_lane(points: RoadPoints, start: Coeffs, width: float, width_sigma: float,
             prior: ShapePrior, use_left: bool, use_right: bool,
             growth_sigma: float = 0.002, iterations: int = 8) -> LaneFit | None:
    """Fit centreline and width to both boundaries at once.

    Unknowns: c0, c1, c2 of the centreline, the lane width w and its growth g
    per metre ahead. A point on the left (s = +1) or right (s = -1) boundary obeys

        cos(theta(x)) * (y - c0 - c1 x - c2 x^2) = s * (w + g x) / 2

    which is linear in the unknowns once theta is taken from the previous
    iteration. Three ideas make it dependable:

    * *Joint shape.* Both lines share c1 and c2, so a solid line on one side
      supplies the shape for a dashed or half-hidden line on the other.
    * *Priors as extra equations.* "w is about 3.6 +- sigma" and "c2 is about
      its previous value" are just more rows. With one visible line the width
      row alone decides w: the parallel-lane rule falls out, no special case.
      g should be zero; a little freedom absorbs the car's nodding, which makes
      parallel lines appear to spread or close (see ``PitchTracker``).
    * *Robust weights.* Each round, a point k sigmas away gets weight
      1 / (1 + k^2) (Cauchy), and beyond a shrinking gate none at all.
    """
    c0, c1, c2 = start
    x, y = points.x, points.y
    solution = np.array([c0, c1, c2, width, 0.0])
    side = np.zeros(len(x))
    used = np.zeros(len(x), dtype=bool)
    residual = np.zeros(len(x))

    for iteration in range(iterations):
        c0, c1, c2, w, g = solution
        sigma = _point_sigma(x, c2)
        cos_t = 1.0 / np.sqrt(1.0 + (c1 + 2 * c2 * x) ** 2)
        distance = cos_t * (y - (c0 + c1 * x + c2 * x * x))
        side = np.where(distance > 0, 1.0, -1.0)
        allowed = np.where(side > 0, use_left, use_right)
        residual = distance - side * (w + g * x) / 2
        gate = (8.0 - 5.0 * iteration / (iterations - 1)) * sigma
        used = allowed & (np.abs(residual) < gate)
        if points.weight[used].sum() < 1.0:
            return None
        robust = points.weight / sigma ** 2 / (1.0 + (residual / sigma) ** 2)
        root = np.sqrt(robust[used])
        design = np.stack([cos_t, cos_t * x, cos_t * x * x,
                           side / 2, side * x / 2], axis=1)[used]
        rows = design * root[:, None]
        target = cos_t[used] * y[used] * root
        # c0 has no prior: where the car sits in its lane is for the paint to say.
        priors = np.diag([0.0, 1 / prior.c1_sigma, 1 / prior.c2_sigma,
                          1 / width_sigma, 1 / growth_sigma])
        prior_target = priors @ np.array([0.0, prior.c1, prior.c2, width, 0.0])
        solution, *_ = np.linalg.lstsq(np.vstack([rows, priors]),
                                       np.concatenate([target, prior_target]), rcond=None)

    used &= _model_error(x, solution[2]) < _MAX_MODEL_ERROR_M
    if points.weight[used].sum() < 1.0:
        return None
    weight = points.weight[used]
    left, right = used & (side > 0), used & (side < 0)
    c0, c1, c2, w, g = (float(v) for v in solution)
    return LaneFit(
        coeffs=(c0, c1, c2), width=w,
        rms_m=float(np.sqrt(np.average(residual[used] ** 2, weights=weight))),
        x_min=float(x[used].min()), x_max=float(x[used].max()),
        support_left=float(points.weight[left].sum()),
        support_right=float(points.weight[right].sum()),
        divergence=g / w)


class PitchTracker:
    """Learns the camera's true pitch from the shape of the lane.

    If the assumed pitch is too small by d radians, a point really at distance
    x is reported at the wrong scale and the lane seems to widen with distance:
    reported y = true y * (1 + d x / h). So the measured widening rate times the
    camera height *is* the pitch error, and integrating it slowly removes it.
    Hills and real lane widening look the same, hence slow and bounded.
    """

    def __init__(self, camera: CameraModel, tau_s: float = 2.0,
                 max_error_rad: float = np.deg2rad(4.5)) -> None:
        self._nominal = camera.pitch_rad
        self._height = camera.height_m
        self._tau = tau_s
        self._max_error = max_error_rad
        self.pitch_rad = camera.pitch_rad

    def update(self, divergence: float, dt: float) -> None:
        error = float(np.clip(divergence * self._height, -0.03, 0.03))
        self.pitch_rad += error * (1.0 - np.exp(-dt / self._tau))
        self.pitch_rad = float(np.clip(self.pitch_rad, self._nominal - self._max_error,
                                       self._nominal + self._max_error))


# ---------------------------------------------------------------------- #
# Helpers shared by both estimators
# ---------------------------------------------------------------------- #
def parallel_curve(coeffs: Coeffs, offset_m: float, x_min: float, x_max: float) -> Coeffs:
    """Quadratic through the curve that runs ``offset_m`` to the left."""
    c0, c1, c2 = coeffs
    x = np.linspace(x_min, max(x_max, x_min + 5.0), 20)
    slope = c1 + 2 * c2 * x
    norm = np.sqrt(1 + slope ** 2)
    moved_x = x - offset_m * slope / norm
    moved_y = c0 + c1 * x + c2 * x * x + offset_m / norm
    k2, k1, k0 = np.polyfit(moved_x, moved_y, 2)
    return float(k0), float(k1), float(k2)


def lane_polyline(coeffs: Coeffs, camera: CameraModel, x_min: float,
                  x_max: float) -> list[tuple[int, int]]:
    """Image pixels of y(x), bottom -> top, clipped to the image."""
    x = np.linspace(x_min, x_max, 30)
    y = coeffs[0] + coeffs[1] * x + coeffs[2] * x * x
    uv = camera.ground_to_pixel(np.stack([x, y], axis=1))
    inside = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < camera.width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < camera.height))
    return [(int(round(u)), int(round(v))) for u, v in uv[inside]]
