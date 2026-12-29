"""Run the perception stack on a video file or webcam and save the result.

    python scripts/run_video.py --input X.mp4 --camera configs/cameras/udacity.yaml \
        --output outputs/y.mp4

``--input 0`` opens the first webcam. Next to the video a ``.json`` with
statistics is written: detections per class, how often a lane was available and
from which source, and the latency of every stage.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.config import PerceptionConfig  # noqa: E402
from perception.geometry import CameraModel  # noqa: E402
from perception.pipeline import PerceptionPipeline  # noqa: E402
from perception.types import ScenePerception  # noqa: E402
from perception.utils import RollingFPS, get_logger  # noqa: E402
from perception.visualize import draw_scene  # noqa: E402

_logger = get_logger("run_video")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="video file, or webcam index")
    parser.add_argument("--camera", required=True, help="camera YAML, see configs/cameras")
    parser.add_argument("--output", help="mp4 to write; omit to only collect statistics")
    parser.add_argument("--start", type=float, default=0.0, help="seconds to skip")
    parser.add_argument("--duration", type=float, help="seconds to process")
    parser.add_argument("--stride", type=int, default=1,
                        help="process every Nth frame (the output keeps real-time speed)")
    parser.add_argument("--fps", type=float, help="input frame rate, if the file does not say")
    parser.add_argument("--width", type=int, default=1280, help="largest processing width")
    parser.add_argument("--bitrate", default="4M", help="output video bitrate")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=0,
                        help="CPU threads; 0 = idle cores only, 1 = best on a busy machine")
    parser.add_argument("--lane-backend", choices=("learned", "classical"), default="learned")
    parser.add_argument("--no-auto-pitch", action="store_true",
                        help="trust the pitch in the camera file")
    parser.add_argument("--no-signs", action="store_true")
    parser.add_argument("--no-detection", action="store_true")
    parser.add_argument("--signs-every", type=int, default=2)
    parser.add_argument("--show", action="store_true", help="open a preview window; q quits")
    return parser.parse_args()


class Mp4Writer:
    """H.264 through ffmpeg if installed (plays in browsers), else OpenCV's mp4v."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float, bitrate: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._ffmpeg = self._opencv = None
        if shutil.which("ffmpeg"):
            self._ffmpeg = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.3f}", "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-b:v", bitrate,
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE)
        else:
            _logger.warning("ffmpeg not found; browsers may not play the result")
            self._opencv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._ffmpeg is not None:
            self._ffmpeg.stdin.write(frame_bgr.tobytes())
        else:
            self._opencv.write(frame_bgr)

    def close(self) -> None:
        if self._ffmpeg is not None:
            self._ffmpeg.stdin.close()
            if self._ffmpeg.wait() != 0:
                raise RuntimeError("ffmpeg failed to encode the video")
        else:
            self._opencv.release()


def read_frames(args: argparse.Namespace) -> tuple[Iterator[tuple[float, np.ndarray]], float]:
    """(timestamp, frame) pairs, and the frame rate after ``--stride``."""
    live = args.input.isdigit()
    if not live and not Path(args.input).is_file():
        raise FileNotFoundError(args.input)
    capture = cv2.VideoCapture(int(args.input) if live else args.input)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {args.input}")
    fps = args.fps or capture.get(cv2.CAP_PROP_FPS)
    if not 1.0 <= fps <= 240.0:  # raw streams report nonsense
        _logger.warning("frame rate %.1f is implausible, assuming 20; use --fps", fps)
        fps = 20.0

    def frames() -> Iterator[tuple[float, np.ndarray]]:
        first = int(args.start * fps)
        last = first + int(args.duration * fps) if args.duration else None
        started = time.monotonic()
        index = 0
        # grab() skips frames without decoding them into an array.
        while (last is None or index < last) and capture.grab():
            if index >= first and (index - first) % args.stride == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                yield (time.monotonic() - started if live else index / fps), frame
            index += 1
        capture.release()

    return frames(), fps / args.stride


def fit_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Shrink wide frames; even sides because H.264 needs them."""
    height, width = frame.shape[:2]
    scale = min(1.0, max_width / width)
    size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
    return frame if size == (width, height) else cv2.resize(frame, size,
                                                            interpolation=cv2.INTER_AREA)


class Statistics:
    """Counts what was perceived, frame by frame."""

    def __init__(self) -> None:
        self.frames = 0
        self.detections: Counter[str] = Counter()
        self.track_ids: dict[str, set[int]] = {}
        self.lane_sources: Counter[str] = Counter()
        self.lane_widths: list[float] = []
        self.signs: Counter[str] = Counter()
        self.lights: Counter[str] = Counter()
        self.latency: dict[str, list[float]] = {}

    def add(self, scene: ScenePerception) -> None:
        self.frames += 1
        self.detections.update(scene.counts_by_class())
        for track in scene.tracks:
            self.track_ids.setdefault(track.class_name, set()).add(track.track_id)
        self.lane_sources[scene.ego_lane.source if scene.ego_lane else "none"] += 1
        if scene.ego_lane and scene.ego_lane.source == "lanes":
            self.lane_widths.append(scene.ego_lane.width_m)
        self.signs.update(sign.label for sign in scene.signs)
        self.lights.update(light.state for light in scene.traffic_lights)
        timings = {**vars(scene.timings), "total_ms": scene.timings.total_ms}
        for name, value in timings.items():
            self.latency.setdefault(name, []).append(value)

    def summary(self) -> dict:
        n = max(1, self.frames)
        seen = self.lane_sources["lanes"] + self.lane_sources["single_lane"]
        return {
            "frames": self.frames,
            "detections_per_class": dict(self.detections),
            "tracks_per_class": {k: len(v) for k, v in self.track_ids.items()},
            "sign_frames": dict(self.signs),
            "traffic_light_frames": dict(self.lights),
            "lane": {
                "available_pct": round(100 * (n - self.lane_sources["none"]) / n, 1),
                "from_paint_pct": round(100 * seen / n, 1),
                "sources": dict(self.lane_sources),
                "median_width_m": round(float(np.median(self.lane_widths)), 2)
                if self.lane_widths else None,
            },
            "latency_ms": {name: {"mean": round(float(np.mean(v)), 1),
                                  "p95": round(float(np.percentile(v, 95)), 1)}
                           for name, v in self.latency.items()},
        }


def main() -> None:
    args = parse_args()
    config = PerceptionConfig(
        device=args.device, cpu_threads=args.threads, lane_backend=args.lane_backend, signs_every=args.signs_every,
        enable_signs=not args.no_signs, enable_detection=not args.no_detection,
        auto_pitch=not args.no_auto_pitch)
    camera = CameraModel.from_yaml(args.camera)
    frames, fps = read_frames(args)

    pipeline: PerceptionPipeline | None = None
    writer: Mp4Writer | None = None
    statistics, rolling = Statistics(), RollingFPS()
    try:
        for timestamp, raw in frames:
            frame = fit_width(raw, args.width)
            size = (frame.shape[1], frame.shape[0])
            if pipeline is None:
                pipeline = PerceptionPipeline(config, camera.scaled(*size))
            scene = pipeline.process(frame, timestamp)
            statistics.add(scene)
            shown_fps = rolling.update(scene.timings.total_ms)
            if args.output or args.show:
                drawn = draw_scene(frame, scene, camera=pipeline.current_camera, fps=shown_fps)
            if args.output:
                writer = writer or Mp4Writer(Path(args.output), size, fps, args.bitrate)
                writer.write(drawn)
            if args.show:
                cv2.imshow("perception (q quits)", drawn)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if statistics.frames % 50 == 0:
                _logger.info("%d frames, %.1f fps", statistics.frames, shown_fps)
    finally:
        if writer is not None:
            writer.close()
    if pipeline is None:
        raise RuntimeError("no frames read; check --start and --input")

    summary = {"input": args.input, "camera": args.camera, "device": pipeline.device,
               "pitch_deg": round(float(np.rad2deg(pipeline.current_camera.pitch_rad)), 2),
               **statistics.summary()}
    if args.output:
        Path(args.output).with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
