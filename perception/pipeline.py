"""One frame in, one ``ScenePerception`` out: the order of things.

    frame -> segmentation -> lanes, free space
          -> detector     -> distances -> tracks
                          -> traffic lights -> state -> voting
          -> signs        -> distances -> voting

Models are loaded only for the stages that are switched on, so any subset runs
without the other weights. Models can also be passed in, which is how the tests
run the whole pipeline without a single network.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from perception.config import PerceptionConfig
from perception.free_space import estimate_free_space, remove_bonnet
from perception.geometry import CameraModel
from perception.lane_fit import LaneConfig
from perception.lanes import ClassicalLaneDetector, LearnedLaneEstimator
from perception.tracker import LabelVoter, ObjectTracker
from perception.types import (
    CLASS_CAR,
    CLASS_CYCLIST,
    CLASS_PEDESTRIAN,
    CLASS_TRAFFIC_LIGHT,
    CLASS_TRUCK,
    ROAD_USER_CLASSES,
    BBox,
    DepthResult,
    Detection,
    EgoLane,
    FreeSpace,
    Lane,
    ScenePerception,
    SegmentationResult,
    StageTimings,
    Track,
    TrafficLight,
    TrafficSign,
)
from perception.utils import Stopwatch, choose_cpu_threads, get_device, get_logger

_logger = get_logger(__name__)

# Typical real heights. They stand in when the ground plane cannot answer and,
# for things on poles, are the only source of distance: an error of 10 % here is
# an error of 10 % in distance. A camera file can override any of them under
# ``object_heights`` to match local signs and signals.
DEFAULT_HEIGHTS_M = {
    CLASS_CAR: 1.5, CLASS_TRUCK: 3.2, CLASS_PEDESTRIAN: 1.7, CLASS_CYCLIST: 1.7,
    CLASS_TRAFFIC_LIGHT: 0.95,
    "sign_stop": 0.75, "sign_yield": 0.78, "sign_speed_limit": 0.6, "sign_other": 0.65,
}

LightClassifier = Callable[[np.ndarray, BBox], tuple[str, float]]


class PerceptionPipeline:
    """Runs every enabled stage and carries state from frame to frame."""

    def __init__(self, config: PerceptionConfig, camera: CameraModel, *,
                 detector=None, segmenter=None, sign_reader=None,
                 light_classifier: LightClassifier | None = None) -> None:
        self.config = config
        self.camera = camera
        self.device = get_device(config.device)
        self._cpu_threads = choose_cpu_threads(config.cpu_threads)
        unknown = set(camera.object_heights) - set(DEFAULT_HEIGHTS_M)
        if unknown:
            raise ValueError(f"unknown object_heights {sorted(unknown)}; "
                             f"known: {sorted(DEFAULT_HEIGHTS_M)}")
        self._heights = {**DEFAULT_HEIGHTS_M, **camera.object_heights}
        learned_lanes = config.enable_lanes and config.lane_backend == "learned"
        needs_mask = config.enable_segmentation and (config.enable_free_space or learned_lanes)
        self._detector = (detector or self._load_detector()) if config.enable_detection else None
        self._segmenter = (segmenter or self._load_segmenter()) if needs_mask else None
        self._sign_reader = (sign_reader or self._load_signs()) if config.enable_signs else None
        self._classify_light = light_classifier or self._load_light_classifier()
        self._depth = self._load_depth() if config.enable_depth else None

        self._classical = ClassicalLaneDetector(camera)
        self._lanes = LearnedLaneEstimator(
            camera, LaneConfig(prob_threshold=config.lane_prob_threshold),
            auto_pitch=config.auto_pitch)
        self._tracker = ObjectTracker(config.track_iou_threshold, config.track_max_age,
                                      config.track_min_hits, locate=self._locate)
        self._sign_voter: LabelVoter = LabelVoter(
            lambda s: s.label, undecided="Unknown sign", min_votes=config.label_min_votes,
            centre=(camera.cx, camera.horizon_row))
        self._light_voter: LabelVoter = LabelVoter(
            lambda light: light.state, min_votes=config.label_min_votes,
            agreeing_reach=LabelVoter.REACH)  # several alike hang side by side
        self.reset()

    def reset(self) -> None:
        """Forget all state; call between videos or game episodes."""
        self._frame_index = 0
        self._last_time: float | None = None
        self._lanes.reset()
        self._tracker.reset()
        self._sign_voter.reset()
        self._light_voter.reset()
        # Last results of stages that do not run on every frame.
        self._segmentation: SegmentationResult | None = None
        self._detections: list[Detection] = []
        self._signs: list[TrafficSign] = []
        self._lights: list[TrafficLight] = []
        self._depth_result: DepthResult | None = None

    # ------------------------------------------------------------------ #
    # Lazy model loading
    # ------------------------------------------------------------------ #
    def _load_detector(self):
        from perception.detector import RoadUserDetector

        c = self.config
        return RoadUserDetector(c.detector_weights, device=c.device,
                                conf=c.confidence_threshold, iou=c.iou_threshold,
                                imgsz=c.input_size)

    def _load_segmenter(self):
        from perception.segmentation import SegmentationModel

        return SegmentationModel(self.config.segmentation_weights, device=self.config.device)

    def _load_signs(self):
        from perception.signs import SignPerception

        c = self.config
        return SignPerception(c.sign_detector_weights, c.sign_classifier_weights,
                              device=c.device, conf=c.sign_confidence_threshold)

    def _load_light_classifier(self) -> LightClassifier | None:
        if not (self.config.enable_detection and self.config.enable_traffic_lights):
            return None
        from perception.signs import classify_light_state

        return classify_light_state

    def _load_depth(self):
        from perception.depth import DepthEstimator

        return DepthEstimator(threads=self._cpu_threads)

    # ------------------------------------------------------------------ #
    # Per-frame work
    # ------------------------------------------------------------------ #
    @property
    def current_camera(self) -> CameraModel:
        """The camera including any pitch correction learned from the lanes."""
        return self._lanes.camera

    def process(self, frame_bgr: np.ndarray, timestamp_s: float) -> ScenePerception:
        """Perceive one frame. Timestamps need not be regular.

        If they run backwards, a new video or game episode has begun, and the
        state of the old one is dropped.
        """
        height, width = frame_bgr.shape[:2]
        if (width, height) != (self.camera.width, self.camera.height):
            raise ValueError(f"frame is {width}x{height} but the camera is "
                             f"{self.camera.width}x{self.camera.height}; "
                             "use CameraModel.scaled()")
        if self._last_time is not None and timestamp_s < self._last_time:
            _logger.info("Time ran backwards: starting afresh")
            self.reset()
        self._last_time = timestamp_s
        self._limit_threads()
        c = self.config
        index = self._frame_index
        self._frame_index += 1

        with Stopwatch() as segmentation_time:
            if self._segmenter is not None and index % c.segment_every == 0:
                self._segmentation = self._segment(frame_bgr)
        with Stopwatch() as lane_time:
            lanes, ego_lane = self._find_lanes(frame_bgr, index, timestamp_s)
            free_space = self._find_free_space(ego_lane)

        detect_now = self._detector is not None and index % c.detect_every == 0
        with Stopwatch() as detection_time:
            if detect_now:
                self._detections = self._detector.detect(frame_bgr)
        with Stopwatch() as tracking_time:
            tracks = self._track(detect_now, timestamp_s)
            if detect_now and self._classify_light is not None:
                self._lights = self._read_lights(frame_bgr, timestamp_s)

        with Stopwatch() as sign_time:
            if self._sign_reader is not None and index % c.signs_every == 0:
                found = [replace(s, seen_at_s=timestamp_s)
                         for s in self._sign_reader.detect(frame_bgr)]
                # After voting: the size, hence distance, depends on the kind of sign.
                self._signs = [self._with_distance(s) for s in self._sign_voter.update(found)]
        with Stopwatch() as depth_time:
            if self._depth is not None and index % c.depth_every == 0:
                self._depth_result = self._depth.predict(frame_bgr)

        return ScenePerception(
            image_width=width, image_height=height,
            detections=list(self._detections), tracks=tracks,
            lanes=lanes, ego_lane=ego_lane, segmentation=self._segmentation,
            signs=list(self._signs), traffic_lights=list(self._lights),
            free_space=free_space, depth=self._depth_result,
            timings=StageTimings(
                detection_ms=detection_time.elapsed_ms, signs_ms=sign_time.elapsed_ms,
                segmentation_ms=segmentation_time.elapsed_ms,
                geometry_ms=lane_time.elapsed_ms + tracking_time.elapsed_ms,
                depth_ms=depth_time.elapsed_ms),
            device=self.device, frame_index=index, timestamp_s=timestamp_s)

    def _limit_threads(self) -> None:
        """Applied on every frame, because ultralytics sets its own number again
        when it runs a model for the first time."""
        if self.device == "cpu":
            import torch

            torch.set_num_threads(self._cpu_threads)

    def _segment(self, frame_bgr: np.ndarray) -> SegmentationResult:
        result = self._segmenter.predict(frame_bgr)
        if self.camera.bonnet_visible:
            return result
        return replace(result, class_map=remove_bonnet(result.class_map))

    def _find_lanes(self, frame_bgr: np.ndarray, index: int,
                    timestamp_s: float) -> tuple[list[Lane], EgoLane | None]:
        if not self.config.enable_lanes:
            return [], None
        if self.config.lane_backend == "classical":
            return self._classical.estimate(frame_bgr)
        if self._segmentation is None:
            return [], None
        if index % self.config.segment_every != 0:
            # Re-measuring an old mask would present stale paint as fresh.
            return [], self._lanes.recall(timestamp_s)
        return self._lanes.estimate(self._segmentation, timestamp_s)

    def _find_free_space(self, ego_lane: EgoLane | None) -> FreeSpace | None:
        if not self.config.enable_free_space or self._segmentation is None:
            return None
        return estimate_free_space(self._segmentation.class_map, self.current_camera, ego_lane)

    def _track(self, detected: bool, timestamp_s: float) -> list[Track]:
        if not self.config.enable_tracking or self._detector is None:
            return []
        if not detected:
            return self._tracker.coast(timestamp_s)
        road_users = [d for d in self._detections if d.class_name in ROAD_USER_CLASSES]
        return self._tracker.update(road_users, timestamp_s)

    def _locate(self, detection: Detection) -> tuple[float, float, float]:
        """(forward, left, sigma of forward) in metres, for the tracker."""
        camera = self.current_camera
        height = self._heights.get(detection.class_name)
        forward, left = camera.object_distance(detection.bbox, height)
        sigma = camera.distance_sigma(forward)
        if detection.bbox[3] >= camera.height - 2:
            sigma += 1.0  # bottom edge outside the image: only a rough bound
        return forward, left, sigma

    def _read_lights(self, frame_bgr: np.ndarray, timestamp_s: float) -> list[TrafficLight]:
        lights = []
        for d in self._detections:
            if d.class_name != CLASS_TRAFFIC_LIGHT:
                continue
            state, certainty = self._classify_light(frame_bgr, d.bbox)
            distance, _ = self.current_camera.object_distance(
                d.bbox, self._heights[CLASS_TRAFFIC_LIGHT], on_ground=False)
            lights.append(TrafficLight(state=state, confidence=d.confidence * certainty,
                                       bbox=d.bbox, distance_m=distance,
                                       seen_at_s=timestamp_s))
        return self._light_voter.update(lights)

    def _with_distance(self, sign: TrafficSign) -> TrafficSign:
        distance, _ = self.current_camera.object_distance(
            sign.bbox, self._heights[f"sign_{sign.kind}"], on_ground=False)
        return replace(sign, distance_m=distance)
