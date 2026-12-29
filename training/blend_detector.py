"""Average the fine-tuned network with the stock one, and pick the best mix.

Fine-tuning gains on the new domain and loses some of the old. The two networks
share a starting point, so the straight line between their weights,

    theta(a) = (1 - a) * theta_stock + a * theta_tuned,

stays in a region of low loss, and a point inside it often beats both ends
(Wortsman et al., "Robust fine-tuning of zero-shot models", 2022). It costs no
training. It works here only because adapt_to_road_users copies COCO's class
rows: with a fresh class layer there would be nothing to average with.

``a`` is chosen on the *dev* part of the held-out data. The numbers we report
come from the *test* part, see training/eval_detector.py.

    python -m training.blend_detector
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics.nn.tasks import DetectionModel, load_checkpoint

from perception.detector import REPO_ROOT, RoadUserDetector
from perception.utils import get_logger
from training.data.kitti import DATASETS
from training.detector_model import adapt_to_road_users
from training.eval_detector import EVAL_CONF, load_set, run_detector, score

_logger = get_logger(__name__)

# Two driving sets and one of ordinary photos, counted equally.
CHOICE_SETS = ("kitti", "comma", "voc")


def blend(stock: DetectionModel, tuned: DetectionModel, alpha: float) -> DetectionModel:
    """Write theta(alpha) into ``stock`` and return it.

    Batch-norm running means and variances are averaged like the weights;
    integer counters are taken from the tuned model.
    """
    tuned_state = tuned.state_dict()
    mixed = {key: (1 - alpha) * value + alpha * tuned_state[key]
             if value.is_floating_point() else tuned_state[key]
             for key, value in stock.state_dict().items()}
    stock.load_state_dict(mixed)
    return stock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stock", default=str(DATASETS / "pretrained" / "yolo11n.pt"))
    parser.add_argument("--tuned", default=str(REPO_ROOT / "runs" / "detector_tuned.pt"))
    parser.add_argument("--alphas", type=float, nargs="+", default=[0, 0.4, 0.6, 0.8, 1])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default=str(REPO_ROOT / "runs" / "detector.pt"))
    parser.add_argument("--report", default=str(REPO_ROOT / "reports" / "detector_blend.json"))
    args = parser.parse_args()

    frames = {name: load_set(name, "dev") for name in CHOICE_SETS}
    report, best = {}, (-1.0, 0.0)
    for alpha in args.alphas:
        stock = adapt_to_road_users(load_checkpoint(args.stock)[0].float())
        tuned = load_checkpoint(args.tuned)[0].float()
        candidate = Path(args.out).with_name(f"detector_blend_{alpha:.2f}.pt")
        torch.save({"model": blend(stock, tuned, alpha).half(), "train_args": {}}, candidate)

        detector = RoadUserDetector(candidate, "auto", conf=EVAL_CONF, light_conf=EVAL_CONF)
        # Pure stock weights report riders the COCO way, see eval_detector.
        results = {name: score(images, run_detector(detector, images, args.threads,
                                                    merge=alpha == 0))
                   for name, images in frames.items()}
        value = float(np.mean([r["mean"]["ap50"] for r in results.values()]))
        report[f"{alpha:.2f}"] = {"choice_score": round(value, 4), **results}
        _logger.info("alpha %.2f: %.3f %s", alpha, value,
                     {k: r["mean"]["ap50"] for k, r in results.items()})
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
        if value > best[0]:
            best = (value, alpha)
            Path(args.out).write_bytes(candidate.read_bytes())
    _logger.info("Best alpha %.2f -> %s", best[1], args.out)


if __name__ == "__main__":
    main()
