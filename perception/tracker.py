"""Giving detections an identity, a smooth distance and a speed over time.

``ObjectTracker`` follows road users in the manner of SORT: predict where every
known object should be now (Kalman filter), match predictions with the new
detections (Hungarian algorithm on box overlap), update, repeat.

``LabelVoter`` follows signs and traffic lights. Their question is a different
one, "what does it say", so it lets successive classifications vote.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TypeVar

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.types import (
    CLASS_CAR,
    CLASS_CYCLIST,
    CLASS_PEDESTRIAN,
    CLASS_TRUCK,
    BBox,
    Detection,
    Track,
    TrafficLight,
    TrafficSign,
)

# A detector may waver between car and truck, or pedestrian and cyclist, for the
# same object, but never between a car and a person.
_GROUPS = {CLASS_CAR: "vehicle", CLASS_TRUCK: "vehicle",
           CLASS_PEDESTRIAN: "person", CLASS_CYCLIST: "person"}
_HISTORY = 30


class ConstantVelocityFilter:
    """Kalman filter for a position (any number of coordinates) and its velocity.

    All coordinates share the same noise, hence one 2x2 covariance ``P`` over
    (position, velocity) serves them all.

    predict:  p <- p + v dt,          P <- F P F' + Q     (uncertainty grows)
    update:   K = P[:, 0] / (P[0, 0] + R)                 (how much to trust z)
              p, v <- p, v + K (z - p),  P <- (I - K H) P (uncertainty shrinks)

    Velocity is never measured. It is inferred because P holds the correlation
    between "further along than predicted" and "faster than believed".
    """

    def __init__(self, position: np.ndarray, position_var: float, velocity_var: float) -> None:
        self.position = np.atleast_1d(np.asarray(position, dtype=float))
        self.velocity = np.zeros_like(self.position)
        self.P = np.diag([position_var, velocity_var]).astype(float)

    def predict(self, dt: float, accel_var: float) -> None:
        """Advance by dt; the unknown acceleration has variance ``accel_var``."""
        F = np.array([[1.0, dt], [0.0, 1.0]])
        effect = np.array([dt * dt / 2.0, dt])  # of one unit of acceleration
        self.position = self.position + self.velocity * dt
        self.P = F @ self.P @ F.T + accel_var * np.outer(effect, effect)

    def update(self, measured: np.ndarray, measurement_var: float) -> None:
        innovation_var = self.P[0, 0] + measurement_var
        gain = self.P[:, 0] / innovation_var
        innovation = np.atleast_1d(measured) - self.position
        # One absurd measurement (a box cut in half by a passing car) may pull
        # the estimate only as far as a 3-sigma one would.
        limit = 3.0 * np.sqrt(innovation_var)
        innovation = np.clip(innovation, -limit, limit)
        self.position = self.position + gain[0] * innovation
        self.velocity = self.velocity + gain[1] * innovation
        self.P = self.P - np.outer(gain, self.P[0])


def iou_matrix(a: np.ndarray, b: np.ndarray, buffer: float = 0.0) -> np.ndarray:
    """Pairwise intersection-over-union of (N, 4) and (M, 4) corner boxes.

    ``buffer`` grows every box by that share of its size first, so that small,
    quick objects still overlap themselves one frame later.
    """
    def grow(boxes: np.ndarray) -> np.ndarray:
        size = boxes[:, 2:] - boxes[:, :2]
        return np.hstack([boxes[:, :2] - buffer * size, boxes[:, 2:] + buffer * size])

    a, b = grow(a.astype(float)), grow(b.astype(float))
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.prod(np.clip(high - low, 0.0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return overlap / np.maximum(area_a[:, None] + area_b[None, :] - overlap, 1e-9)


def _to_centre_size(bbox: BBox) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def _to_corners(state: np.ndarray) -> BBox:
    cx, cy = state[:2]
    w, h = np.maximum(state[2:], 1.0)
    return (int(round(cx - w / 2)), int(round(cy - h / 2)),
            int(round(cx + w / 2)), int(round(cy + h / 2)))


# (forward m, left m, sigma of forward m) of a detection; see geometry.
Locator = Callable[[Detection], tuple[float, float, float]]


@dataclass
class _Tracked:
    """Internal state behind one public ``Track``."""

    track_id: int
    detection: Detection
    box: ConstantVelocityFilter
    range: ConstantVelocityFilter | None = None    # forward distance, metres
    lateral: float = 0.0                           # metres, + = left; held while unseen
    hits: int = 1
    missed: int = 0
    class_votes: dict[str, float] = field(default_factory=dict)
    centers: list[tuple[float, float]] = field(default_factory=list)


class ObjectTracker:
    """SORT-style multi-object tracker with distance and relative speed.

    A track is published after ``min_hits`` matches, which hides one-frame false
    alarms, and survives ``max_age`` missed detections, which bridges short
    occlusions. ``Track.time_since_update`` counts detector runs without a match.
    """

    # Box noise as a share of box height, as in SORT/DeepSORT: detectors err in
    # proportion to an object's size.
    _BOX_SIGMA = 0.05
    _BOX_ACCEL = 1.5          # heights per s^2
    _RANGE_ACCEL_MPS2 = 3.0   # typical unmodelled relative acceleration
    _SPEED_KNOWN_SIGMA = 2.5  # publish rel_speed once its sigma is below this

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 10, min_hits: int = 2,
                 locate: Locator | None = None) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._locate = locate
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Tracked] = []
        self._next_id = 1
        self._last_time: float | None = None

    def update(self, detections: list[Detection], timestamp_s: float) -> list[Track]:
        """Match this frame's detections and return the confirmed tracks."""
        self._advance(timestamp_s)
        pairs = self._match(detections)
        matched_tracks = {t for t, _ in pairs}
        matched_detections = {d for _, d in pairs}
        for t, d in pairs:
            self._absorb(self._tracks[t], detections[d])
        for t, track in enumerate(self._tracks):
            if t not in matched_tracks:
                track.missed += 1
        for d, detection in enumerate(detections):
            if d not in matched_detections:
                self._tracks.append(self._start(detection))
        self._tracks = [
            t for t in self._tracks
            # An unconfirmed track must be seen again at once or it was noise.
            if t.missed <= (self.max_age if t.hits >= self.min_hits else 0)]
        return self._published()

    def coast(self, timestamp_s: float) -> list[Track]:
        """A frame on which the detector did not run: predict only."""
        self._advance(timestamp_s)
        return self._published()

    # -- internals ------------------------------------------------------- #
    def _advance(self, timestamp_s: float) -> None:
        dt = 0.0 if self._last_time is None else max(0.0, timestamp_s - self._last_time)
        self._last_time = timestamp_s
        for track in self._tracks:
            height = max(track.box.position[3], 1.0)
            track.box.predict(dt, (self._BOX_ACCEL * height) ** 2)
            if track.range is not None:
                track.range.predict(dt, self._RANGE_ACCEL_MPS2 ** 2)

    def _match(self, detections: list[Detection]) -> list[tuple[int, int]]:
        if not self._tracks or not detections:
            return []
        predicted = np.array([_to_corners(t.box.position) for t in self._tracks])
        seen = np.array([d.bbox for d in detections])
        iou = iou_matrix(predicted, seen, buffer=0.15)
        for t, track in enumerate(self._tracks):
            for d, detection in enumerate(detections):
                if (_GROUPS.get(track.detection.class_name)
                        != _GROUPS.get(detection.class_name)):
                    iou[t, d] = 0.0
        # The Hungarian algorithm maximises total overlap over all pairings;
        # greedy matching can steal the best partner of a neighbour.
        rows, columns = linear_sum_assignment(-iou)
        return [(int(t), int(d)) for t, d in zip(rows, columns)
                if iou[t, d] >= self.iou_threshold]

    def _start(self, detection: Detection) -> _Tracked:
        state = _to_centre_size(detection.bbox)
        sigma = self._BOX_SIGMA * max(state[3], 1.0)
        track = _Tracked(track_id=self._next_id, detection=detection,
                         box=ConstantVelocityFilter(state, sigma ** 2, (20 * sigma) ** 2),
                         class_votes={detection.class_name: detection.confidence},
                         centers=[detection.center])
        self._next_id += 1
        self._measure_position(track, detection)
        return track

    def _absorb(self, track: _Tracked, detection: Detection) -> None:
        sigma = self._BOX_SIGMA * max(detection.bbox[3] - detection.bbox[1], 1)
        track.box.update(_to_centre_size(detection.bbox), sigma ** 2)
        track.hits += 1
        track.missed = 0
        votes = track.class_votes
        votes[detection.class_name] = votes.get(detection.class_name, 0.0) + detection.confidence
        winner = max(votes, key=votes.get)
        if winner != detection.class_name:
            # Keep the voted class; class_id must agree with it, and the last
            # detection that carried this class knows the right id.
            detection = replace(detection, class_name=winner, class_id=track.detection.class_id)
        track.detection = detection
        track.centers = (track.centers + [detection.center])[-_HISTORY:]
        self._measure_position(track, detection)

    def _measure_position(self, track: _Tracked, detection: Detection) -> None:
        if self._locate is None:
            return
        forward, left, sigma = self._locate(detection)
        if not (np.isfinite(forward) and np.isfinite(left)):
            return
        if track.range is None:
            track.range = ConstantVelocityFilter(forward, sigma ** 2, 10.0 ** 2)
        else:
            track.range.update(forward, sigma ** 2)
        # A camera measures direction to a pixel or two, but far distances badly.
        # The sideways position is direction times distance and inherits that
        # error, so filtering it on its own locks on to false sideways speeds.
        # We take the direction as measured and filter the distance alone.
        if forward > 0.1:
            track.lateral = left / forward * max(0.0, float(track.range.position[0]))

    def _published(self) -> list[Track]:
        return [self._publish(t) for t in self._tracks if t.hits >= self.min_hits]

    def _publish(self, t: _Tracked) -> Track:
        distance = lateral = speed = None
        if t.range is not None:
            distance = max(0.0, float(t.range.position[0]))
            lateral = t.lateral
            if t.range.P[1, 1] < self._SPEED_KNOWN_SIGMA ** 2:
                speed = float(t.range.velocity[0])
        box = replace(t.detection, bbox=_to_corners(t.box.position))
        return Track(track_id=t.track_id, detection=box, hits=t.hits,
                     time_since_update=t.missed, center_history=list(t.centers),
                     distance_m=distance, lateral_m=lateral, rel_speed_mps=speed)


# ---------------------------------------------------------------------- #
# Signs and traffic lights
# ---------------------------------------------------------------------- #
Item = TypeVar("Item", TrafficSign, TrafficLight)


@dataclass
class _Voted:
    latest: TrafficSign | TrafficLight
    examples: dict[str, TrafficSign | TrafficLight] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    sightings: dict[str, int] = field(default_factory=dict)
    missed: int = 0


class LabelVoter:
    """Publishes a sign or light only once its label has been seen repeatedly.

    Every sighting adds its confidence to its label's score, and all scores
    decay by ``decay`` per sighting. One wrong reading cannot outvote several
    right ones, yet a light that really turns green wins within 2-3 frames.
    """

    # Weight of an "I can't tell" reading: it may be reported if nothing better
    # comes, but one real reading beats it.
    _UNDECIDED_WEIGHT = 0.1
    # How far a box may move between looks and still be the same object, in box
    # sizes: normally, and if it reads the same and moves as if we pass it.
    REACH = 1.5
    PASSING_REACH = 4.0

    def __init__(self, label_of: Callable[[Item], str], undecided: str = "unknown",
                 min_votes: int = 2, decay: float = 0.6, max_missed: int = 2,
                 agreeing_reach: float = PASSING_REACH,
                 centre: tuple[float, float] | None = None) -> None:
        """``agreeing_reach``: reach for equal labels; pass ``REACH`` for lights.

        ``centre`` is where the road vanishes. Fixed objects we drive past move
        away from it; if given, the wide reach works in that direction only.
        """
        self._label_of = label_of
        self.agreeing_reach = agreeing_reach
        self.centre = centre
        self.undecided = undecided
        self.min_votes = min_votes
        self.decay = decay
        self.max_missed = max_missed
        self._objects: list[_Voted] = []

    def reset(self) -> None:
        self._objects = []

    def update(self, items: list[Item]) -> list[Item]:
        pairs = self._match(items)
        matched_items = {i for _, i in pairs}
        for o, i in pairs:
            self._vote(self._objects[o], items[i])
        matched_objects = {o for o, _ in pairs}
        for o, entry in enumerate(self._objects):
            if o not in matched_objects:
                entry.missed += 1
        self._objects = [o for o in self._objects if o.missed <= self.max_missed]
        for i, item in enumerate(items):
            if i not in matched_items:
                entry = _Voted(latest=item)
                self._vote(entry, item)
                self._objects.append(entry)
        published = [self._publish(o) for o in self._objects]
        return [p for p in published if p is not None]

    def _match(self, items: list[Item]) -> list[tuple[int, int]]:
        """Pair by centre distance in units of size: these boxes are tiny.

        Signs sweep outwards as we pass them, by more than their own width
        between two looks at highway speed. ``_is_passing`` decides which pairs
        may be that far apart; all others have to be close.
        """
        if not self._objects or not items:
            return []
        old = np.array([_to_centre_size(o.latest.bbox) for o in self._objects])
        new = np.array([_to_centre_size(i.bbox) for i in items])
        apart = np.linalg.norm(old[:, None, :2] - new[None, :, :2], axis=2)
        size = (old[:, None, 2:].max(axis=2) + new[None, :, 2:].max(axis=2)) / 2
        cost = np.minimum(apart / np.maximum(size, 1.0), 10.0)
        reach = np.array([[self.agreeing_reach
                           if self._is_passing(entry, item, old[o], new[i]) else self.REACH
                           for i, item in enumerate(items)]
                          for o, entry in enumerate(self._objects)])
        rows, columns = linear_sum_assignment(np.where(cost < reach, cost, 100.0))
        return [(int(o), int(i)) for o, i in zip(rows, columns) if cost[o, i] < reach[o, i]]

    def _is_passing(self, entry: _Voted, item: Item, old: np.ndarray, new: np.ndarray) -> bool:
        """Same decided label, not shrinking, and moving away from ``centre``.

        "Unknown" agrees with nothing: otherwise a confirmed stop sign would hand
        its label to any unreadable sign nearby.
        """
        label = self._label_of(item)
        if label == self.undecided or label != self._winner(entry):
            return False
        if new[2:].max() < 0.9 * old[2:].max():
            return False
        if self.centre is None:
            return True
        return bool(np.linalg.norm(new[:2] - self.centre) > np.linalg.norm(old[:2] - self.centre))

    @staticmethod
    def _winner(entry: _Voted) -> str:
        return max(entry.scores, key=entry.scores.get)

    def _vote(self, entry: _Voted, item: Item) -> None:
        label = self._label_of(item)
        entry.latest, entry.missed = item, 0
        entry.scores = {k: v * self.decay for k, v in entry.scores.items()}
        weight = self._UNDECIDED_WEIGHT if label == self.undecided else 1.0
        entry.scores[label] = entry.scores.get(label, 0.0) + weight * item.confidence
        entry.sightings[label] = entry.sightings.get(label, 0) + 1
        entry.examples[label] = item

    def _publish(self, entry: _Voted) -> Item | None:
        """The voted label where the object was last seen.

        Distance is that of the latest look, not an average: we move between
        looks, so an average lags behind. The controller filters it together
        with its own motion. ``seen_at_s`` marks repeats as what they are.
        """
        winner = self._winner(entry)
        if entry.sightings[winner] < self.min_votes:
            return None
        latest = entry.latest
        return replace(entry.examples[winner], bbox=latest.bbox,
                       distance_m=latest.distance_m, seen_at_s=latest.seen_at_s)
