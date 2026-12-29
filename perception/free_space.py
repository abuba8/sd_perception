"""Where is there road to drive on? Read off the segmentation mask."""

from __future__ import annotations

import numpy as np

from perception.geometry import CameraModel
from perception.types import SEG_EGO, SEG_LANE, SEG_ROAD, EgoLane, FreeSpace

_CAR_HALF_WIDTH_M = 1.0
_LOOKAHEAD_M = np.arange(3.0, 60.0, 0.5)


def remove_bonnet(class_map: np.ndarray) -> np.ndarray:
    """Relabel "ego car" pixels for a camera that cannot see its own car.

    In the training photos the bottom of the picture is nearly always bonnet, so
    the network says "ego car" there out of habit. Each such pixel takes the
    label of the first other pixel above it: road stays road, pavement stays
    pavement, and a car standing right in front of us is not turned into road.
    """
    ego = class_map == SEG_EGO
    if not ego.any():
        return class_map
    # Row of the nearest non-ego pixel at or above each pixel; -1 = none.
    rows = np.where(ego, -1, np.arange(len(class_map))[:, None])
    source = np.maximum.accumulate(rows, axis=0)
    filled = np.take_along_axis(class_map, np.maximum(source, 0), axis=0)
    return np.where(source >= 0, filled, SEG_ROAD).astype(class_map.dtype)


def estimate_free_space(class_map: np.ndarray, camera: CameraModel,
                        ego_lane: EgoLane | None = None) -> FreeSpace:
    """Drivable corridor per column, and the clear distance along our path.

    Seen from the car, the first thing in a column that is not road hides
    whatever is behind it. So each column is scanned upwards from the bottom and
    stops at the first non-road pixel; road further up does not count.
    """
    height, width = class_map.shape
    from_bottom = class_map[::-1]
    # Our own bonnet covers the lowest rows; the scan starts above it.
    not_ego = from_bottom != SEG_EGO
    start = np.where(not_ego.any(axis=0), not_ego.argmax(axis=0), height)
    above_ego = np.arange(height)[:, None] >= start
    blocked = ~np.isin(from_bottom, (SEG_ROAD, SEG_LANE)) & above_ego
    first_blocked = np.where(blocked.any(axis=0), blocked.argmax(axis=0), height)

    free = first_blocked > start
    profile = np.where(free, height - first_blocked, height)
    return FreeSpace(profile=profile.astype(int).tolist(), coverage=float(free.mean()),
                     distance_ahead_m=_distance_ahead(class_map, camera, ego_lane))


def _distance_ahead(class_map: np.ndarray, camera: CameraModel,
                    ego_lane: EgoLane | None) -> float | None:
    """How far a car-wide strip along the lane (or straight on) stays on road.

    None if the strip is already blocked, or not visible, where it starts.
    """
    height, width = class_map.shape
    path = ego_lane.y_at(_LOOKAHEAD_M) if ego_lane else np.zeros_like(_LOOKAHEAD_M)
    across = np.linspace(-_CAR_HALF_WIDTH_M, _CAR_HALF_WIDTH_M, 7)
    x = np.repeat(_LOOKAHEAD_M, len(across))
    y = (path[:, None] + across[None, :]).ravel()
    uv = np.round(camera.ground_to_pixel(np.stack([x, y], axis=1)))
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    labels = np.full(len(x), SEG_EGO)
    pixels = uv[inside].astype(int)
    labels[inside] = class_map[pixels[:, 1], pixels[:, 0]]

    labels = labels.reshape(-1, len(across))
    known = (labels != SEG_EGO).sum(axis=1)
    road = np.isin(labels, (SEG_ROAD, SEG_LANE)).sum(axis=1)
    visible = known >= 4
    if not visible.any():
        return None
    # Tolerate a stray pixel or two; a pedestrian covers more than that nearby.
    clear = ~visible | (road >= 0.7 * known)
    first = int(np.argmax(visible))
    stop = np.nonzero(~clear[first:])[0]
    if len(stop) == 0:
        return float(_LOOKAHEAD_M[np.nonzero(visible)[0][-1]])
    return float(_LOOKAHEAD_M[first + stop[0] - 1]) if stop[0] > 0 else None
