"""Writes what happened during a drive: an annotated video and a CSV log."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from control.closed_loop import Step
from perception.geometry import CameraModel
from perception.visualize import draw_scene

_FIELDS = ("t", "speed_mps", "target_speed_mps", "steer", "throttle", "brake", "mode", "reason",
           "lane_c0", "lane_c1", "lane_c2", "lane_confidence", "lane_source", "objects", "signs",
           "lights", "free_road_m", "perception_ms")


def telemetry(step: Step) -> dict[str, object]:
    """One CSV row: what the car saw and did. Contains no ground truth."""
    scene, command, ego = step.scene, step.command, step.observation.ego
    lane = scene.ego_lane
    c0, c1, c2 = lane.coeffs if lane else (None, None, None)
    return {
        "t": round(ego.timestamp_s, 3),
        "speed_mps": round(ego.speed_mps, 3),
        "target_speed_mps": round(command.target_speed_mps, 2),
        "steer": round(command.steer, 4),
        "throttle": round(command.throttle, 3),
        "brake": round(command.brake, 3),
        "mode": command.mode,
        "reason": command.reason,
        "lane_c0": c0, "lane_c1": c1, "lane_c2": c2,
        "lane_confidence": round(lane.confidence, 3) if lane else None,
        "lane_source": lane.source if lane else None,
        # class@distance,lateral#box, enough to replay a drive through the controller
        "objects": " ".join(f"{t.class_name}@{t.distance_m:.1f},{t.lateral_m:.2f}"
                            f"#{','.join(str(int(v)) for v in t.bbox)}#{t.time_since_update}"
                            for t in scene.tracks if t.distance_m is not None
                            and t.lateral_m is not None),
        "signs": " ".join(f"{s.kind}{s.speed_limit_kmh or ''}@{s.distance_m or -1:.1f}"
                          f"#{','.join(str(int(v)) for v in s.bbox)}#{s.confidence:.2f}"
                          for s in scene.signs),
        "lights": " ".join(f"{z.state}@{z.distance_m or -1:.1f}"
                           f"#{','.join(str(int(v)) for v in z.bbox)}#{z.confidence:.2f}"
                           for z in scene.traffic_lights),
        "free_road_m": scene.free_space.distance_ahead_m if scene.free_space else None,
        "perception_ms": round(1000 * step.perception_s),
    }


class CsvLog:
    """Telemetry rows, flushed as they come so that a crash loses nothing."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, _FIELDS)
        self._writer.writeheader()

    def add(self, step: Step) -> None:
        self._writer.writerow(telemetry(step))
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class VideoLog:
    """Annotated frames as mp4."""

    def __init__(self, path: Path, fps: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path, self._fps = path, fps
        self._writer: cv2.VideoWriter | None = None

    def add(self, picture_bgr: np.ndarray) -> None:
        if self._writer is None:           # the size is known only now
            height, width = picture_bgr.shape[:2]
            self._writer = cv2.VideoWriter(str(self._path), cv2.VideoWriter_fourcc(*"mp4v"),
                                           self._fps, (width, height))
        self._writer.write(picture_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()


def picture(step: Step, camera: CameraModel | None = None) -> np.ndarray:
    """The camera frame with everything the car saw and decided drawn on it."""
    return draw_scene(step.observation.frame_bgr, step.scene, step.command, camera=camera,
                      speed_mps=step.observation.ego.speed_mps)


class DriveRecorder:
    """Both logs side by side: ``<path>.mp4`` and ``<path>.csv``."""

    def __init__(self, path: Path, camera: CameraModel | None = None, fps: float = 10.0) -> None:
        self._camera = camera
        self._csv = CsvLog(path.with_suffix(".csv"))
        self._video = VideoLog(path.with_suffix(".mp4"), fps)

    def add(self, step: Step) -> None:
        self._csv.add(step)
        self._video.add(picture(step, self._camera))

    def close(self) -> None:
        self._csv.close()
        self._video.close()
