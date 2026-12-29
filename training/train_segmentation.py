"""Fine-tune the two-headed segmentation network on comma10k (real dashcam frames).

The run is planned by a *budget*: it ends after ``--epochs`` or ``--minutes``,
whichever comes first, and the learning rate always completes its full
warm-up-then-cosine curve over that budget. On a busy laptop CPU you cannot
know beforehand how many steps fit in an hour, and a run that is cut off while
its learning rate is still high is much worse than a shorter planned one.

Default command (CPU, 80 minutes)::

    python -m training.data.comma10k                       # once: get the data
    python -m training.train_segmentation --minutes 80

On a GPU, train longer on bigger crops, for example::

    python -m training.train_segmentation --minutes 0 --epochs 40 --batch 16 \\
        --crops 384x640 480x640 --workers 4 --train-early-layers

``--encoder-weights`` is the ImageNet checkpoint resnet18d_ra2-48a79e06.pth from
https://github.com/rwightman/pytorch-image-models/releases/tag/v0.1-weights.
It is downloaded when missing. ``--init`` continues from a finished checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from perception.models.segnet import SegNet, load_segnet, save_segnet
from perception.segmentation import autocast_for
from perception.types import SEG_CLASS_NAMES
from perception.utils import get_device, get_logger
from training.data.comma10k import DEFAULT_ROOT, Comma10kDataset, CropBatchSampler
from training.eval_segmentation import SegmentationScorer

_logger = get_logger("train_segmentation")

ENCODER_URL = ("https://github.com/rwightman/pytorch-image-models/releases/download/"
               "v0.1-weights/resnet18d_ra2-48a79e06.pth")

# Semantic loss weight per class. Without them the network could ignore lane
# paint (under 1% of pixels) and vehicles and still have a low average loss.
CLASS_WEIGHTS = {"road": 1.0, "lane_marking": 2.5, "undrivable": 0.8,
                 "movable": 2.0, "ego_car": 1.0}
LANE_POSITIVE_WEIGHT = 3.0
LANE_LOSS_WEIGHT = 2.0         # the car steers from this head


@dataclass
class Losses:
    semantic: torch.Tensor
    lane_bce: torch.Tensor
    lane_dice: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.semantic + LANE_LOSS_WEIGHT * (self.lane_bce + self.lane_dice)


def compute_losses(semantic_logits: torch.Tensor, lane_logits: torch.Tensor,
                   labels: torch.Tensor, lane: torch.Tensor,
                   class_weights: torch.Tensor) -> Losses:
    """Cross-entropy for the classes; weighted BCE plus Dice for lane paint.

    BCE judges every pixel on its own, so with 1% positives it is dominated by
    easy background. Dice, ``1 - 2|P∩T| / (|P|+|T|)``, looks at overlap only and
    ignores correct background altogether. BCE keeps the gradients smooth.
    """
    # Classes are compared at half resolution (a quarter of the work); the lane
    # head is compared at full resolution, where thin lines live.
    half = (labels.shape[1] // 2, labels.shape[2] // 2)
    small_labels = F.interpolate(labels[:, None].float(), half, mode="nearest")[:, 0].long()
    small_logits = F.interpolate(semantic_logits.float(), half, mode="bilinear",
                                 align_corners=False)
    semantic = F.cross_entropy(small_logits, small_labels, weight=class_weights)

    lane_logits = F.interpolate(lane_logits.float(), lane.shape[1:], mode="bilinear",
                                align_corners=False)[:, 0]
    bce = F.binary_cross_entropy_with_logits(
        lane_logits, lane, pos_weight=lane.new_tensor(LANE_POSITIVE_WEIGHT))
    prob = lane_logits.sigmoid()
    dice = 1 - (2 * (prob * lane).sum() + 1) / (prob.sum() + lane.sum() + 1)
    return Losses(semantic, bce, dice)


def learning_rate_factor(progress: float, warmup: float = 0.05) -> float:
    """Linear warm-up, then half a cosine down to 1% of the peak."""
    if progress < warmup:
        return max(0.01, progress / warmup)
    t = min(1.0, (progress - warmup) / (1.0 - warmup))
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def update_average(average: SegNet, model: SegNet, step: int, decay: float = 0.998) -> None:
    """Exponential moving average of the weights: a free, smoother model.

    The decay starts low, so the random initial decoder is forgotten quickly.
    """
    decay = min(decay, (1 + step) / (10 + step))
    current = model.state_dict()
    for name, value in average.state_dict().items():
        if value.is_floating_point():
            value.lerp_(current[name], 1 - decay)
        else:
            value.copy_(current[name])


@torch.inference_mode()
def quick_check(model: SegNet, data: Comma10kDataset, count: int, device: str) -> dict:
    """Score the first ``count`` validation frames; only used to watch progress."""
    model.eval()
    scorer = SegmentationScorer()
    for i in range(min(count, len(data))):
        image, labels, _ = data[i]
        with autocast_for(device):
            semantic, lane = model(image[None].to(device))
        size = labels.shape
        semantic = F.interpolate(semantic.float(), size, mode="bilinear", align_corners=False)
        lane = F.interpolate(lane.float(), size, mode="bilinear", align_corners=False)
        scorer.add(semantic.argmax(1)[0].cpu().numpy().astype(np.uint8),
                   lane.sigmoid()[0, 0].cpu().numpy(), labels.numpy().astype(np.uint8))
    return scorer.summary()


def build_optimizer(model: SegNet, lr: float) -> torch.optim.AdamW:
    """The pretrained encoder learns 4x slower than the new decoder.

    Weight decay is skipped for biases and batch-norm scales (1-D tensors).
    """
    groups = []
    for is_encoder in (True, False):
        for decay in (True, False):
            params = [p for name, p in model.named_parameters()
                      if p.requires_grad and name.startswith("encoder.") == is_encoder
                      and (p.ndim > 1) == decay]
            groups.append({"params": params, "weight_decay": 0.02 if decay else 0.0,
                           "peak_lr": lr * (0.25 if is_encoder else 1.0)})
    return torch.optim.AdamW(groups, lr=lr)


def early_layers(model: SegNet) -> list[nn.Module]:
    """The encoder's stem and first stage: generic edge and colour filters."""
    return [model.encoder.conv1, model.encoder.bn1, model.encoder.layer1]


def parse_size(text: str) -> tuple[int, int]:
    height, width = text.lower().split("x")
    return int(height), int(width)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lane + semantic segmentation.")
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/segmentation"))
    parser.add_argument("--encoder-weights", type=Path,
                        default=Path("datasets/pretrained/resnet18d_ra2-48a79e06.pth"))
    parser.add_argument("--init", type=Path, help="checkpoint to continue from")
    parser.add_argument("--minutes", type=float, default=80, help="time budget, 0 = none")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--crops", type=parse_size, nargs="+", default=[(256, 448), (320, 448)],
                        help="HxW crop shapes, multiples of 32")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--train-early-layers", action="store_true",
                        help="also fine-tune the stem and first stage (use on a GPU)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-every", type=float, default=5, help="minutes")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(0)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.init:
        model, _ = load_segnet(args.init)
    else:
        if not args.encoder_weights.exists():
            args.encoder_weights.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(ENCODER_URL, str(args.encoder_weights))
        model = SegNet(encoder_weights=args.encoder_weights)
    # channels_last (NHWC) is the layout CPU and GPU convolutions prefer.
    model = model.to(device, memory_format=torch.channels_last)
    average = copy.deepcopy(model).eval()
    # These layers see the largest feature maps. Back-propagating through them
    # costs a quarter of each step, and ImageNet already taught them to see edges.
    frozen = [] if args.train_early_layers else early_layers(model)
    for layer in frozen:
        layer.requires_grad_(False)

    train = Comma10kDataset(args.data, "train")
    val = Comma10kDataset(args.data, "val")
    sampler = CropBatchSampler(len(train), args.batch, args.crops, args.seed)
    loader = DataLoader(train, batch_sampler=sampler, num_workers=args.workers,
                        persistent_workers=args.workers > 0)
    optimizer = build_optimizer(model, args.lr)
    class_weights = torch.tensor([CLASS_WEIGHTS[n] for n in SEG_CLASS_NAMES], device=device)
    total_steps = args.epochs * len(loader)
    budget_s = args.minutes * 60 or math.inf
    _logger.info("%d training frames, at most %d steps, device %s", len(train), total_steps, device)

    def checkpoint(name: str) -> None:
        scores = quick_check(average, val, 60, device)
        _logger.info("step %d: 60-frame check mIoU %.3f lane IoU %.3f lane F1 %.3f",
                     step, scores["mean_iou"], scores["lane_head"]["iou"],
                     scores["lane_head"]["f1"])
        save_segnet(average, args.out / name, step=step, epochs=step / len(loader),
                    train_frames=len(train), minutes=(time.time() - started) / 60)

    started = last_save = last_log = time.time()
    step, history, running = 0, [], []
    progress = 0.0
    while progress < 1.0:
        for image, labels, lane in loader:
            now = time.time()
            progress = max(step / total_steps, (now - started) / budget_s)
            if progress >= 1.0:
                break
            for group in optimizer.param_groups:
                group["lr"] = group["peak_lr"] * learning_rate_factor(progress)
            image = image.to(device, memory_format=torch.channels_last)
            model.train()
            for layer in frozen:
                layer.eval()             # keep their batch-norm statistics as well
            with autocast_for(device):
                semantic_logits, lane_logits = model(image)
            losses = compute_losses(semantic_logits, lane_logits, labels.to(device),
                                    lane.to(device), class_weights)
            optimizer.zero_grad(set_to_none=True)
            losses.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            step += 1
            update_average(average, model, step)

            running.append([losses.semantic.item(), losses.lane_bce.item(),
                            losses.lane_dice.item()])
            if step % 50 == 0:
                semantic, bce, dice = np.mean(running, axis=0)
                running.clear()
                seconds = (time.time() - last_log) / 50
                last_log = time.time()
                history.append({"step": step, "minutes": (last_log - started) / 60,
                                "semantic": semantic, "lane_bce": bce, "lane_dice": dice})
                _logger.info("step %d %.0f%% semantic %.3f lane bce %.3f dice %.3f, %.2f s/step",
                             step, 100 * progress, semantic, bce, dice, seconds)
                (args.out / "history.json").write_text(json.dumps(history, indent=1))
            if time.time() - last_save > args.save_every * 60:
                checkpoint("last.pt")
                last_save = time.time()
    checkpoint("final.pt")
    _logger.info("done: %d steps in %.1f min", step, (time.time() - started) / 60)


if __name__ == "__main__":
    main()
