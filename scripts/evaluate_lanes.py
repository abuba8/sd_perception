"""How accurate is the ego lane, in metres? Three independent answers.

    python scripts/evaluate_lanes.py synthetic     # geometry only, exact truth
    python scripts/evaluate_lanes.py comma10k      # network vs hand-drawn labels
    python scripts/evaluate_lanes.py pitch         # learned camera angle vs truth

synthetic  Lanes of known shape are drawn as perfect masks and measured. Shows
           the error of the fitting itself, without a network.
comma10k   Held-out real photos. The same estimator runs on the hand-drawn lane
           labels and on the network's output; the difference in metres is what
           the network costs us. Not absolute truth: both share the camera model.
pitch      comma.ai's calib_challenge drives come with the true camera angle.
           ``auto_pitch`` has to find it from the lanes, starting at 0. Download
           labeled/0..4 (.hevc, .txt) from github.com/commaai/calib_challenge
           into datasets/videos/comma as calib0.hevc, calib0.txt, ...

Results are merged into reports/pipeline.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perception.geometry import CameraModel  # noqa: E402
from perception.lanes import LearnedLaneEstimator  # noqa: E402
from perception.types import SegmentationResult  # noqa: E402
from tests.lane_scenes import centre_error, render  # noqa: E402

REPORT = ROOT / "reports" / "pipeline.json"
CAMERAS = ROOT / "configs" / "cameras"

# name -> (largest curvature, options for the renderer)
SCENES: dict[str, tuple[float, dict]] = {
    "solid + dashed line": (0.02, {}),
    "both dashed": (0.02, {"left": "dashed"}),
    "tight bends, R > 25 m": (0.04, {}),
    "heavy noise": (0.02, {"noise": 1.0}),
    "only the solid line": (0.02, {"right": "none"}),
    "only the dashed line": (0.02, {"left": "none"}),
    "stop line across": (0.02, {"stop_line_at": 9.0}),
    "zebra crossing": (0.02, {"zebra_at": 8.0}),
    "no paint, road edges": (0.02, {"left": "none", "right": "none"}),
}


def spread(errors: list[float]) -> dict:
    """Mean, 95th percentile and count of a list of errors in metres."""
    if not errors:
        return {"n": 0}
    return {"mean_m": round(float(np.mean(errors)), 3),
            "p95_m": round(float(np.percentile(errors, 95)), 3), "n": len(errors)}


def synthetic(samples: int) -> dict:
    """Single frames with random offset +-0.8 m, heading +-0.1 rad and curvature."""
    camera = CameraModel.from_yaml(CAMERAS / "sim.yaml")
    results = {}
    for name, (max_curvature, options) in SCENES.items():
        rng = np.random.default_rng(0)
        near, far, missing = [], [], 0
        for i in range(samples):
            truth = (rng.uniform(-0.8, 0.8), rng.uniform(-0.1, 0.1),
                     rng.uniform(-max_curvature, max_curvature))
            scene = render(camera, *truth, dash_phase=rng.uniform(0, 12), seed=i, **options)
            _, ego = LearnedLaneEstimator(camera).estimate(scene, 0.0)
            if ego is None:
                missing += 1
                continue
            near.append(float(centre_error(ego, *truth, np.arange(5.0, 15.1)).mean()))
            if ego.x_max_m > 16.0:
                x = np.arange(15.0, min(25.1, ego.x_max_m))
                far.append(float(centre_error(ego, *truth, x).mean()))
        results[name] = {"5-15 m": spread(near), "15-25 m": spread(far), "missing": missing}
        print(name, results[name], flush=True)
    return results


def comma10k(samples: int) -> dict:
    """Compare lanes from predicted masks with lanes from labelled masks."""
    from perception.segmentation import SegmentationModel

    root = ROOT / "datasets" / "comma10k_640"
    names = (root / "val.txt").read_text().split()
    names = list(np.random.default_rng(0).permutation(names)[:samples])
    model = SegmentationModel(str(ROOT / "weights" / "segmentation.pt"))
    errors: dict[str, list[float]] = {"5-15 m": [], "15-25 m": []}
    outcome: Counter[str] = Counter()
    for name in names:
        frame = cv2.imread(str(root / "images" / Path(name).with_suffix(".jpg")))
        label = cv2.imread(str(root / "lanes" / Path(name).with_suffix(".png")), 0)
        classes = cv2.imread(str(root / "labels" / Path(name).with_suffix(".png")), 0)
        camera = CameraModel.from_yaml(CAMERAS / "comma.yaml").scaled(*frame.shape[1::-1])
        drawn = SegmentationResult(classes, label.astype(np.float32) / 255.0)
        # The mounting angle of each photo's car is unknown: find it on the
        # labels, then use that same camera for both.
        finder = LearnedLaneEstimator(camera, auto_pitch=True)
        for i in range(20):
            finder.estimate(drawn, i * 0.2)
        _, wanted = LearnedLaneEstimator(finder.camera).estimate(drawn, 0.0)
        _, found = LearnedLaneEstimator(finder.camera).estimate(model.predict(frame), 0.0)
        if wanted is None or wanted.source != "lanes" or wanted.confidence < 0.6:
            outcome["label has no clear lane"] += 1
            continue
        if found is None or found.source == "road":
            outcome["missed"] += 1
            continue
        gap = abs(found.y_at(8.0) - wanted.y_at(8.0))
        outcome["different lane (> 1 m apart)" if gap > 1.0 else "same lane"] += 1
        if gap > 1.0:
            continue
        for key, x in (("5-15 m", np.arange(5.0, 15.1)), ("15-25 m", np.arange(15.0, 25.1))):
            if x[-1] <= min(wanted.x_max_m, found.x_max_m) + 1.0:
                errors[key].append(float(np.abs(found.y_at(x) - wanted.y_at(x)).mean()))
    result = {"photos": len(names), "outcome": dict(outcome),
              **{key: spread(values) for key, values in errors.items()}}
    print(result)
    return result


def pitch(samples: int) -> dict:
    """Final auto_pitch estimate against the mean true pitch of each drive."""
    from perception.segmentation import SegmentationModel

    model = SegmentationModel(str(ROOT / "weights" / "segmentation.pt"))
    folder = ROOT / "datasets" / "videos" / "comma"
    results = {}
    for index in range(5):
        capture = cv2.VideoCapture(str(folder / f"calib{index}.hevc"))
        estimator = None
        taken, frame_index, step = 0, 0, 4  # 20 fps footage, 5 estimates per second
        while taken < samples and capture.grab():
            if frame_index % step == 0:
                frame = cv2.resize(capture.retrieve()[1], (640, 480),
                                   interpolation=cv2.INTER_AREA)
                if estimator is None:
                    camera = CameraModel.from_yaml(CAMERAS / "comma.yaml").scaled(640, 480)
                    estimator = LearnedLaneEstimator(camera, auto_pitch=True)
                estimator.estimate(model.predict(frame), frame_index / 20.0)
                taken += 1
            frame_index += 1
        truth = np.loadtxt(folder / f"calib{index}.txt")[:frame_index, 0]
        results[f"drive {index}"] = {
            "true_deg": round(float(np.rad2deg(np.nanmean(truth))), 2),
            "found_deg": round(float(np.rad2deg(estimator.camera.pitch_rad)), 2)}
        print(index, results[f"drive {index}"], flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("synthetic", "comma10k", "pitch"))
    parser.add_argument("--samples", type=int, default=200,
                        help="scenes per case, photos, or frames per drive")
    args = parser.parse_args()
    result = {"synthetic": synthetic, "comma10k": comma10k, "pitch": pitch}[args.what](args.samples)
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    report[f"lanes_{args.what}"] = result
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
