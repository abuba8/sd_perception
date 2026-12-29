"""The autopilot for a web page: the usual pipeline and controller, other networks.

Nothing about driving is decided here. ``perception.pipeline`` and
``control.controller`` run unchanged; only the four PyTorch networks are
replaced by their ONNX versions, which the page runs on the visitor's GPU.

Running a network in a browser is asynchronous, the pipeline is not. So each
frame's networks run first, and the pipeline then finds the answers waiting.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from control.controller import DrivingController
from perception import seg_image, yolo_onnx
from perception.config import PerceptionConfig
from perception.detector import DETECTOR_CLASSES, RoadUserDetector, far_window
from perception.geometry import CameraModel
from perception.pipeline import PerceptionPipeline
from perception.signs import SignPerception, far_look, sign_batch
from perception.types import CLASS_TRAFFIC_LIGHT, EgoState, SegmentationResult
from perception.visualize import draw_scene

CAMERA = Path(__file__).resolve().parents[2] / "configs" / "cameras" / "sim.yaml"

# (network name, input) -> its outputs
Run = Callable[[str, np.ndarray], Awaitable[list[np.ndarray]]]


class _Detector(RoadUserDetector):
    """``RoadUserDetector`` whose network has already run."""

    def __init__(self, config: PerceptionConfig) -> None:
        self.conf, self.iou = config.confidence_threshold, config.iou_threshold
        self.imgsz = config.input_size
        self.light_conf, self.zoom_lights = 0.25, True
        self._class_map = {i: i for i in range(len(DETECTOR_CLASSES))}
        self._light_ids = [DETECTOR_CLASSES.index(CLASS_TRAFFIC_LIGHT)]
        self._answers: list[np.ndarray] = []

    async def prepare(self, frame: np.ndarray, run: Run) -> None:
        x0, y0, x1, y1 = far_window(frame)
        self._answers = [(await run("detector", yolo_onnx.to_network(image, self.imgsz)))[0]
                         for image in (frame, frame[y0:y1, x0:x1])]

    def _infer(self, image, model_classes):
        return yolo_onnx.from_network(self._answers.pop(0), image.shape[:2], self.imgsz,
                                      min(self.conf, self.light_conf), self.iou, model_classes)


class _Signs(SignPerception):
    """``SignPerception`` whose networks have already run."""

    def __init__(self, config: PerceptionConfig) -> None:
        self.conf, self.imgsz, self.look_far = config.sign_confidence_threshold, None, True

    async def prepare(self, frame: np.ndarray, run: Run) -> None:
        imgsz = self._input_size(frame)
        (x1, y1, x2, y2), far_imgsz = far_look(frame, imgsz)
        self._answers = [
            (await run("sign_detector", yolo_onnx.to_network(image, size)))[0]
            for image, size in ((frame, imgsz), (frame[y1:y2, x1:x2], far_imgsz))]
        self._found = super().find_boxes(frame)
        boxes = self._found[0]
        self._names = np.zeros((0, 44), np.float32)
        if len(boxes):
            # One at a time: a GPU is quickest with an input shape it has seen before.
            batch = sign_batch(frame, boxes)
            logits = np.concatenate([(await run("sign_classifier", batch[i:i + 1]))[0]
                                     for i in range(len(batch))])
            powers = np.exp(logits - logits.max(axis=1, keepdims=True))
            self._names = powers / powers.sum(axis=1, keepdims=True)

    def _run_detector(self, image, imgsz):
        boxes, scores, _ = yolo_onnx.from_network(self._answers.pop(0), image.shape[:2], imgsz,
                                                  self.conf, 0.5)
        return boxes, scores

    def find_boxes(self, frame_bgr):
        return self._found

    def classify(self, frame_bgr, boxes):
        return self._names


class _Segmenter:
    """``SegmentationModel`` whose network has already run."""

    async def prepare(self, frame: np.ndarray, run: Run) -> None:
        image = seg_image.to_network(frame)
        semantic, lane = await run("segmentation", np.ascontiguousarray(
            image.transpose(2, 0, 1)[None], np.float32))
        scores = np.ascontiguousarray(semantic[0].transpose(1, 2, 0))
        self._result = seg_image.from_network(scores, 1 / (1 + np.exp(-lane[0, 0])),
                                              image.shape[:2], frame.shape[:2])

    def predict(self, frame_bgr: np.ndarray) -> SegmentationResult:
        return self._result


class _Pipeline(PerceptionPipeline):
    def _limit_threads(self) -> None:
        """There is no PyTorch whose threads could be limited."""


class WebPilot:
    """Camera picture and speed in, command and annotated picture out."""

    def __init__(self, run: Run) -> None:
        self._run = run
        config = PerceptionConfig(device="cpu", cpu_threads=1)
        self._every = config.signs_every
        self._detector, self._signs, self._segmenter = _Detector(config), _Signs(config), _Segmenter()
        self._pipeline = _Pipeline(config, CameraModel.from_yaml(CAMERA), detector=self._detector,
                                   segmenter=self._segmenter, sign_reader=self._signs)
        self._controller = DrivingController()
        self._count = 0

    def reset(self) -> None:
        """Call when the car is on a new road."""
        self._pipeline.reset()
        self._controller.reset()
        self._count = 0

    def take_over(self) -> None:
        """Call when the human hands over the wheel; ``drive`` also ran before."""
        self._controller.take_over()

    async def perceive(self, frame_bgr: np.ndarray, timestamp_s: float):
        """One ``ScenePerception``, exactly as ``PerceptionPipeline.process`` builds it."""
        await self._segmenter.prepare(frame_bgr, self._run)
        await self._detector.prepare(frame_bgr, self._run)
        if self._count % self._every == 0:
            await self._signs.prepare(frame_bgr, self._run)
        self._count += 1
        return self._pipeline.process(frame_bgr, timestamp_s)

    async def drive(self, jpeg: bytes, speed_mps: float, timestamp_s: float,
                    delay_s: Callable[[], float]) -> tuple[dict, bytes]:
        """``delay_s`` tells how far the world has moved on since the picture was taken."""
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        started = time.perf_counter()
        scene = await self.perceive(frame, timestamp_s)
        fps = 1.0 / max(time.perf_counter() - started, 1e-3)   # networks included
        command = self._controller.step(scene, EgoState(speed_mps, timestamp_s + delay_s()))
        view = draw_scene(frame, scene, command, camera=self._pipeline.current_camera,
                          speed_mps=speed_mps, fps=fps)
        return asdict(command), cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
