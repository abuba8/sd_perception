"""Render the perception demos on real, unseen footage, one after the other.

    python scripts/render_demos.py                 # all of them
    python scripts/render_demos.py --only udacity_project city_lights
    python scripts/render_demos.py --seconds 2     # quick check of each clip

Clips are public GitHub files. Missing ones are downloaded to datasets/videos/.
Each demo becomes outputs/<name>.mp4 plus <name>.json with statistics; a summary
of all runs, including seconds of computing per second of video, is written to
outputs/demos.json. A demo that is already there is skipped unless --force.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = ROOT / "datasets" / "videos"
OUTPUTS = ROOT / "outputs"
_RAW = "https://raw.githubusercontent.com/"


@dataclass(frozen=True)
class Demo:
    """One clip and how to run it."""

    file: str               # below datasets/videos
    source: str             # below raw.githubusercontent.com
    camera: str             # below configs/cameras, without .yaml
    start: float
    seconds: float
    stride: int = 2         # half the frames: same speed on screen, half the work
    options: tuple[str, ...] = ()


_UDACITY = "udacity/CarND-Advanced-Lane-Lines/master/"
_COMMA = "commaai/calib_challenge/main/"
_COMMA_FPS = ("--fps", "20")  # raw HEVC streams do not store their frame rate
DEMOS: dict[str, Demo] = {
    # Motorway; the pale concrete bridge at 21-24 s hides the paint.
    "udacity_project": Demo("udacity/project_video.mp4", _UDACITY + "project_video.mp4",
                            "udacity", 15.0, 20.0),
    # Tar seams that look like lines, and the dark underpass at 4 s.
    "udacity_challenge": Demo("udacity/challenge_video.mp4", _UDACITY + "challenge_video.mp4",
                              "udacity_challenge", 0.0, 16.0),
    # Forest road: tight bends, sun flecks, glare.
    "udacity_harder": Demo("udacity/harder_challenge_video.mp4",
                           _UDACITY + "harder_challenge_video.mp4", "udacity", 0.0, 20.0),
    # US town street; stops behind a car at a red light.
    "city_lights": Demo("comma/calib4.hevc", _COMMA + "labeled/4.hevc", "comma", 8.0, 20.0,
                        options=_COMMA_FPS),
    # Snowy street with green lights at both ends.
    "winter_lights": Demo("comma/calib9.hevc", _COMMA + "unlabeled/9.hevc", "comma", 2.0, 24.0,
                          options=_COMMA_FPS),
    # People and cyclists in Tokyo, filmed on foot. There is no lane to find; its
    # one painted line would only mislead auto-pitch.
    "city_people": Demo("city/video.mp4", "theAIGuysCode/Object-Detection-API/master/"
                        "data/video/video.mp4", "street", 0.0, 10.0,
                        options=("--no-auto-pitch",)),
    # Dense queue on a Beijing ring road.
    "city_traffic": Demo("city/yolop.mp4", "hustvl/YOLOP/main/inference/videos/1.mp4",
                         "yolop", 0.0, 8.9),
}


def fetch(demo: Demo) -> Path:
    """Path of the clip, downloading it first if needed."""
    path = VIDEOS / demo.file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {demo.source}")
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(_RAW + demo.source, partial)
        partial.replace(path)
    return path


def render(name: str, demo: Demo, length: float, extra: list[str]) -> dict:
    """Run scripts/run_video.py in its own process, so memory is freed between clips."""
    output = OUTPUTS / f"{name}.mp4"
    started = time.monotonic()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_video.py"), "--input", str(fetch(demo)),
         "--camera", str(ROOT / "configs" / "cameras" / f"{demo.camera}.yaml"),
         "--output", str(output), "--start", str(demo.start), "--duration", str(length),
         "--stride", str(demo.stride), *demo.options, *extra],
        check=True, stdout=subprocess.DEVNULL)
    spent = time.monotonic() - started
    statistics = json.loads(output.with_suffix(".json").read_text())
    return {"video_s": length, "compute_s": round(spent, 1),
            "compute_s_per_video_s": round(spent / length, 1),
            "size_mb": round(output.stat().st_size / 1e6, 1), "lane": statistics["lane"],
            "tracks_per_class": statistics["tracks_per_class"],
            "traffic_light_frames": statistics["traffic_light_frames"],
            "sign_frames": statistics["sign_frames"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=DEMOS, help="demos to render")
    parser.add_argument("--seconds", type=float, help="at most this much of each clip")
    parser.add_argument("--threads", type=int, default=0, help="see run_video.py")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true", help="render again if present")
    args = parser.parse_args()

    OUTPUTS.mkdir(exist_ok=True)
    summary_path = OUTPUTS / "demos.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name in args.only or DEMOS:
        length = min(DEMOS[name].seconds, args.seconds or DEMOS[name].seconds)
        done = summary.get(name, {}).get("video_s", 0.0) >= length
        if done and (OUTPUTS / f"{name}.mp4").exists() and not args.force:
            print(f"{name}: already rendered, use --force to repeat")
            continue
        summary[name] = render(name, DEMOS[name], length,
                               ["--threads", str(args.threads), "--device", args.device])
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(name, json.dumps(summary[name]), flush=True)


if __name__ == "__main__":
    main()
