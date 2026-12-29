"""May the autopilot take the wheel from a human right now?

The controller follows the lane it sees. That is only safe from inside a lane:
from the pavement, the edge line of the road looks like the edge of a lane, and
the car would drive on along the pavement; on the wrong side it would keep to
the wrong side. So a human who asks for the autopilot there keeps the wheel and
is told where to go. Judged from the camera only, like everything else.
"""

from __future__ import annotations

from control.config import ControlConfig
from perception.types import EgoLane, FreeSpace, ScenePerception


class TakeoverRule:
    """Call ``step`` for every image; the answer is "" once all is well."""

    def __init__(self, config: ControlConfig) -> None:
        self._cfg = config
        self._good_s = 0.0
        self._advice = "looking at the road"

    def step(self, scene: ScenePerception, dt: float) -> str:
        """What the human should do first, or "" if the autopilot can take over."""
        advice = self._judge(scene.ego_lane, scene.free_space)
        if advice:
            self._good_s, self._advice = 0.0, advice
        else:
            self._good_s += dt
            if self._good_s >= self._cfg.takeover_steady_s:
                self._advice = ""
        return self._advice

    def _judge(self, lane: EgoLane | None, road: FreeSpace | None) -> str:
        cfg = self._cfg
        if road is not None and not road.on_road:
            return "steer back onto the road"
        if lane is None or lane.source != "lanes" or lane.confidence < cfg.lane_good_confidence:
            return "steer into a lane of the road"
        if not cfg.takeover_min_width_m <= lane.width_m <= cfg.lane_max_width_m:
            return "steer into a lane of the road"       # a hard shoulder, a parking bay
        if road is not None and self._is_wrong_side(road):
            return "steer to the right-hand side of the road"
        if (abs(lane.coeffs[0]) > cfg.takeover_max_offset_m
                or abs(lane.coeffs[1]) > cfg.takeover_max_slope):
            return "line up with your lane"
        return ""

    def _is_wrong_side(self, road: FreeSpace) -> bool:
        """One lane to our right and none to our left: the oncoming lane.

        More than one to the right is the fast lane of a motorway.
        """
        cfg = self._cfg
        return (road.left_of_lane_m < cfg.takeover_lane_m
                <= road.right_of_lane_m < 2 * cfg.takeover_lane_m)
