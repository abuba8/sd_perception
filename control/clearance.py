"""Is the road ahead really clear? A second opinion for low speed.

The detector answers "where are cars and people?", segmentation answers "where
is road?". They fail in different ways: a car that fills half the picture may no
longer be recognised as a car, but it is certainly not road. Hence two rules:

1. Absence of a detection is not evidence of absence. Whoever stood right in
   front of us when we stopped is assumed to be there still, until they are seen
   leaving, or until segmentation shows free road beyond the place where they were.
2. If free road ends close ahead and no known object explains it, slow down.

Neither may block the car for ever, because segmentation errs too: after a long
wait it creeps forward at walking pace, with all other rules still active. If road
still ends right at the bumper it waits a second time before it goes on, about
100 s in all. A real car should ask a human instead.
"""

from __future__ import annotations

from control.config import ControlConfig
from control.obstacles import Obstacle
from perception.types import FreeSpace


class ClearanceGuard:
    """Remembers what blocks the way at low speed."""

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self.creeping = False
        self._road_end_s: float | None = None    # odometer position where road ends
        self._short_images = 0                   # images in a row that agree on this
        self._clear_images = 0                   # images in a row with a long free road
        self._blocked_s: float | None = None     # what we wait behind
        self._who: Obstacle | None = None        # ...if it was a detected object
        self._waited_s = 0.0
        self._second_wait = False

    def observe(self, free_space: FreeSpace | None, s_image: float) -> None:
        """Take in the free distance measured in one image."""
        cfg = self._cfg
        if free_space is None or free_space.distance_ahead_m is None:
            # "None" can mean blocked from the first metre on. It proves nothing,
            # so what was known before stays valid.
            self._clear_images = 0
            return
        distance = free_space.distance_ahead_m
        if distance < cfg.clearance_short_m:
            self._short_images += 1
            self._clear_images = 0
        else:
            self._clear_images += 1
            self._short_images = 0
        self._road_end_s = s_image + distance

    def advance(self, ahead: list[Obstacle], tracked: list[Obstacle], s_now: float,
                speed_mps: float, dt: float) -> None:
        """Update what we are waiting for. ``ahead``: confirmed obstacles."""
        cfg = self._cfg
        slow = speed_mps < cfg.clearance_hold_speed_mps
        reach = cfg.camera_to_bumper_m + cfg.clearance_hold_gap_m
        close = [o for o in ahead if o.in_corridor and o.along.x - s_now < reach]
        if close and slow:
            self._who = min(close, key=lambda o: o.along.x)
            self._blocked_s = self._who.along.x
            self._waited_s = 0.0
            self.creeping = self._second_wait = False
            return
        end = self._unexplained_end(ahead, s_now)
        if self._blocked_s is None and end is not None and slow and end - s_now < reach:
            self._who, self._blocked_s, self._waited_s = None, end, 0.0
        if self._blocked_s is None:
            return

        seen_leaving = self._who is not None and any(o is self._who for o in tracked)
        beyond = self._blocked_s - s_now + cfg.clearance_beyond_m
        road_is_clear = (self._clear_images >= cfg.clearance_images
                         and self._road_end_s is not None
                         and self._road_end_s - s_now >= beyond)
        if seen_leaving or road_is_clear or s_now > self._blocked_s:
            self._blocked_s, self._who = None, None
            self.creeping = self._second_wait = False
            return
        still_short = self._short_images >= cfg.clearance_images
        if self.creeping:
            end = self._road_end_s
            touching = (still_short and end is not None and end > s_now
                        and end - s_now < cfg.camera_to_bumper_m + cfg.clearance_margin_m)
            if touching and not self._second_wait:
                self.creeping, self._second_wait = False, True
                self._blocked_s, self._waited_s = end, 0.0
            return
        self._waited_s += dt
        patience = cfg.clearance_blocked_wait_s if still_short else cfg.clearance_unknown_wait_s
        self.creeping = self._waited_s > patience

    def hold_gap(self, s_now: float) -> float | None:
        """Bumper distance to what we wait behind, or None if nothing holds us."""
        if self._blocked_s is None or self.creeping:
            return None
        return self._blocked_s - s_now - self._cfg.camera_to_bumper_m

    def room(self, ahead: list[Obstacle], s_now: float) -> float | None:
        """Metres left to where unexplained non-road begins; None if there is none."""
        end = None if self.creeping else self._unexplained_end(ahead, s_now)
        if end is None:
            return None
        return end - s_now - self._cfg.camera_to_bumper_m - self._cfg.clearance_margin_m

    def _unexplained_end(self, ahead: list[Obstacle], s_now: float) -> float | None:
        """Where the road ends, if nearby, agreed on, and not due to a known object."""
        cfg = self._cfg
        if self._road_end_s is None or self._short_images < cfg.clearance_images:
            return None
        end = self._road_end_s
        known = any(o.in_corridor and o.along.x < end + 5.0 for o in ahead)
        return None if known or end < s_now else end
