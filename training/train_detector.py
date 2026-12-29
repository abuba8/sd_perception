"""Fine-tune YOLO11n on real driving images.

Full recipe, from nothing (CPU times are for one core)::

    python -m training.data.kitti              # download, 390 MB
    python -m training.data.comma10k           # download, ~3 GB
    python -m training.data.voc                # download, 440 MB
    python -m training.detector_teacher        # pseudo-labels
    python -m training.data.detector_mix       # training tiles
    python -m training.train_detector          # this file
    python -m training.blend_detector          # mix with stock weights, on dev data
    python -m training.eval_detector           # before/after scores, on test data

On a GPU, more data and time help::

    python -m training.detector_teacher --kitti 3712 --comma 5000
    python -m training.data.detector_mix --kitti-passes 4
    python -m training.train_detector --epochs 40 --batch 32 --freeze 0

There is no validation during training. Picking the best epoch on the
validation set would tune the model to it; we fix the schedule in advance, take
the last weights, and look at the validation set once.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer

from perception.detector import REPO_ROOT
from perception.utils import get_device, get_logger
from training.data.kitti import DATASETS
from training.detector_model import (
    Bf16DetectionModel,
    adapt_to_road_users,
    export_checkpoint,
)
from training.detector_teacher import cpu_has_bf16

_logger = get_logger(__name__)


class RoadUserTrainer(DetectionTrainer):
    """Ultralytics' trainer, starting from our adapted network."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = adapt_to_road_users(weights.float())
        if cpu_has_bf16(self.device.type):
            model.__class__ = Bf16DetectionModel
        return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", default=str(DATASETS / "pretrained" / "yolo11n.pt"))
    parser.add_argument("--data", default=str(DATASETS / "road_users" / "road_users.yaml"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--freeze", type=int, default=5,
                        help="leave the first N layers as they are")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1, help="CPU threads")
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the data to use")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="detector", help="run folder under runs/")
    parser.add_argument("--resume", action="store_true", help="continue run --name")
    parser.add_argument("--out", default=str(REPO_ROOT / "runs" / "detector_tuned.pt"))
    args = parser.parse_args()

    device = get_device(args.device)
    torch.set_num_threads(args.threads)
    run_dir = REPO_ROOT / "runs" / args.name
    last = run_dir / "weights" / "last.pt"

    overrides = dict(
        model=str(last) if args.resume else args.weights,
        data=args.data, epochs=args.epochs, batch=args.batch, fraction=args.fraction,
        device=device, workers=args.workers, seed=0,
        project=str(run_dir.parent), name=run_dir.name, exist_ok=True,
        resume=str(last) if args.resume else False,
        # Tiles are all 640x480. rect=True keeps that shape instead of padding
        # to a square; it also switches mosaic off, whose job (several scenes
        # in one image) detector_mix has already done.
        imgsz=640, rect=True, val=False, plots=False, amp=device != "cpu",
        # Fine-tuning: a small step size with a short warm-up, decaying to 5 %.
        optimizer="AdamW", lr0=args.lr, lrf=0.05, cos_lr=True, warmup_epochs=0.3,
        warmup_bias_lr=args.lr, nbs=args.batch, weight_decay=5e-4, freeze=args.freeze,
        # Augmentation: mirror, zoom +-30 %, shift, colour (weather, exposure).
        fliplr=0.5, scale=0.3, translate=0.1, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
    )
    trainer = RoadUserTrainer(overrides=overrides)
    # Ultralytics raises the thread count to all cores while setting up.
    trainer.add_callback("on_train_start", lambda _: torch.set_num_threads(args.threads))
    trainer.train()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    export_checkpoint(str(last), args.out)
    _logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
