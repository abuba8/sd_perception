"""Train SignNet (43 GTSRB classes + background) on real crops.

Default command (CPU, one thread):
    python -m training.train_sign_classifier --epochs 12 --threads 1
Longer, on a GPU or Apple silicon:
    python -m training.train_sign_classifier --epochs 40 --samples-per-epoch 39000 --device auto

Needs datasets/signs_src (see training/data/gtsrb.py) and, for background
crops, the output of ``python -m training.data.gtsdb``. Hard negatives mined by
``python -m training.train_sign_detector --mine-negatives`` are used if present.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from perception.models.signnet import BACKGROUND_ID, INPUT_SIZE, SignNet
from perception.utils import get_device, get_logger
from training.data import gtsdb, gtsrb

_logger = get_logger(__name__)
HARD_NEGATIVES = Path("datasets/sign_hard_negatives.npz")
HARD_NEGATIVE_REPEAT = 4


def overlaps_any(box: tuple[float, ...], others: np.ndarray) -> bool:
    """True if ``box`` touches any of the (N,4) boxes."""
    if len(others) == 0:
        return False
    return bool(((others[:, 0] < box[2]) & (others[:, 2] > box[0])
                 & (others[:, 1] < box[3]) & (others[:, 3] > box[1])).any())


def background_crops(split: str, per_photo: int, seed: int = 0) -> np.ndarray:
    """Cut random sign-free squares out of GTSDB photos of one split."""
    rng = np.random.default_rng(seed)
    crops = []
    for name, entry in gtsdb.load_index().items():
        if entry["split"] != split:
            continue
        photo = cv2.imread(str(gtsdb.DEFAULT_OUTPUT / "images" / f"{name}.jpg"))
        height, width = photo.shape[:2]
        signs = np.array([b["bbox"] for b in entry["boxes"]]).reshape(-1, 4)
        for _ in range(per_photo):
            side = int(np.exp(rng.uniform(math.log(14), math.log(110))))
            x, y = rng.integers(0, width - side), rng.integers(0, height - side)
            if not overlaps_any((x, y, x + side, y + side), signs):
                crops.append(cv2.resize(photo[y:y + side, x:x + side],
                                        (gtsrb.CACHE_SIZE, gtsrb.CACHE_SIZE)))
    return np.array(crops, np.uint8)


def random_view(images: torch.Tensor, rois: torch.Tensor) -> torch.Tensor:
    """Turn cached 64x64 crops into augmented network inputs.

    Everything here imitates something that happens at run time:
    window jitter (imperfect detector boxes), rotation (leaning poles), low
    resolution (distant signs), exposure, colour cast and sensor noise.
    There is deliberately NO horizontal flip: it would turn "keep left" into
    "keep right" while keeping the old label, and mirror digits.
    """
    n = len(images)
    centre = (rois[:, :2] + rois[:, 2:]) / 2
    size = rois[:, 2:] - rois[:, :2]
    centre = centre + size * (torch.rand(n, 2) - 0.5) * 0.18
    size = size * (0.92 + 0.60 * torch.rand(n, 1)) * (0.90 + 0.20 * torch.rand(n, 2))
    angle = torch.deg2rad((torch.rand(n) - 0.5) * 24)

    # affine_grid maps output coordinates (-1..1) to input coordinates (-1..1).
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = torch.cos(angle) * size[:, 0]
    theta[:, 0, 1] = -torch.sin(angle) * size[:, 0]
    theta[:, 1, 0] = torch.sin(angle) * size[:, 1]
    theta[:, 1, 1] = torch.cos(angle) * size[:, 1]
    theta[:, :, 2] = centre * 2 - 1
    grid = F.affine_grid(theta, (n, 3, INPUT_SIZE, INPUT_SIZE), align_corners=False)
    x = F.grid_sample(images, grid, padding_mode="border", align_corners=False)

    # Shrink and re-enlarge in groups: one resize call needs one size.
    groups = []
    for group in x.chunk(8):
        side = int(torch.randint(11, INPUT_SIZE + 1, (1,)))
        small = F.interpolate(group, size=side, mode="area")
        groups.append(F.interpolate(small, size=INPUT_SIZE, mode="bilinear", align_corners=False))
    x = torch.cat(groups)

    gain = torch.exp(torch.rand(n, 1, 1, 1) * 1.6 - 0.9)
    cast = 1 + (torch.rand(n, 3, 1, 1) - 0.5) * 0.2
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    contrast = 0.6 + 0.8 * torch.rand(n, 1, 1, 1)
    x = ((x - mean) * contrast + mean) * gain * cast
    return (x + torch.randn_like(x) * 0.03 * torch.rand(n, 1, 1, 1)).clamp(0, 1)


def plain_view(images: torch.Tensor, rois: torch.Tensor, padding: float = 1.1) -> torch.Tensor:
    """The un-augmented view: the sign box enlarged by ``padding``, as at run time."""
    centre, size = (rois[:, :2] + rois[:, 2:]) / 2, (rois[:, 2:] - rois[:, :2]) * padding
    theta = torch.zeros(len(images), 2, 3)
    theta[:, 0, 0], theta[:, 1, 1] = size[:, 0], size[:, 1]
    theta[:, :, 2] = centre * 2 - 1
    grid = F.affine_grid(theta, (len(images), 3, INPUT_SIZE, INPUT_SIZE), align_corners=False)
    return F.grid_sample(images, grid, padding_mode="border", align_corners=False)


def to_tensor(images_bgr: np.ndarray) -> torch.Tensor:
    """(N,H,W,3) uint8 BGR -> (N,3,H,W) float RGB in 0..1."""
    return torch.from_numpy(images_bgr[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255


@torch.inference_mode()
def predict_probabilities(model: SignNet, images: np.ndarray, rois: np.ndarray,
                          device: str = "cpu") -> np.ndarray:
    """Class probabilities (N,44) for cached crops, without augmentation."""
    model.eval()
    out = []
    for start in range(0, len(images), 256):
        part = slice(start, start + 256)
        view = plain_view(to_tensor(images[part]), torch.from_numpy(rois[part]))
        out.append(model(view.to(device)).softmax(dim=1).cpu())
    return torch.cat(out).numpy()


def full_frame_rois(count: int) -> np.ndarray:
    """ROI for crops that have no margin. 0.8 leaves room for window jitter."""
    return np.tile(np.array([[0.1, 0.1, 0.9, 0.9]], np.float32), (count, 1))


def load_training_data(background_per_photo: int) -> tuple[dict, dict]:
    """Return (train, val) dicts of images / rois / labels, background included."""
    parts = []
    for split, crops in zip(("train", "val"),
                            gtsrb.split_by_track(gtsrb.read_crops(gtsrb.DEFAULT_ROOT, "Train.csv"))):
        images, rois, labels = gtsrb.load_arrays(crops)
        negatives = [background_crops(split, background_per_photo)]
        if HARD_NEGATIVES.exists():
            hard = np.load(HARD_NEGATIVES)[split]
            # Few but valuable: show each one more often than an easy crop.
            negatives.append(np.repeat(hard, HARD_NEGATIVE_REPEAT if split == "train" else 1, axis=0))
        background = np.concatenate(negatives)
        parts.append({
            "images": np.concatenate([images, background]),
            "rois": np.concatenate([rois, full_frame_rois(len(background))]),
            "labels": np.concatenate([labels, np.full(len(background), BACKGROUND_ID)]),
        })
        _logger.info("%s: %d sign crops, %d background crops", split, len(images), len(background))
    return parts[0], parts[1]


def sampling_weights(labels: np.ndarray) -> torch.Tensor:
    """Draw rare classes more often: weight = 1/sqrt(class count).

    Class sizes range from 180 to 2,000. Full balancing (1/count) would repeat
    the 6 tracks of a rare class so often that they are simply memorised; the
    square root is a common middle way.
    """
    counts = np.bincount(labels, minlength=BACKGROUND_ID + 1)
    return torch.from_numpy(1.0 / np.sqrt(counts[labels])).double()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-epoch", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--background-per-photo", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("weights/sign_classifier.pt"))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = get_device(args.device)
    train, val = load_training_data(args.background_per_photo)
    weights = sampling_weights(train["labels"])
    labels = torch.from_numpy(train["labels"])
    rois = torch.from_numpy(train["rois"])

    model = SignNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * (args.samples_per_epoch // args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps)

    best, history, start = 0.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.multinomial(weights, args.samples_per_epoch, replacement=True)
        losses = []
        for batch in order.split(args.batch_size)[:args.samples_per_epoch // args.batch_size]:
            view = random_view(to_tensor(train["images"][batch.numpy()]), rois[batch])
            loss = F.cross_entropy(model(view.to(device)), labels[batch].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        predicted = predict_probabilities(model, val["images"], val["rois"], device).argmax(1)
        correct = predicted == val["labels"]
        # Mean of per-class accuracies: rare classes count as much as common ones.
        balanced = float(np.mean([correct[val["labels"] == c].mean() for c in range(BACKGROUND_ID + 1)]))
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4),
                        "val_accuracy": round(float(correct.mean()), 4),
                        "val_balanced_accuracy": round(balanced, 4),
                        "minutes": round((time.time() - start) / 60, 1)})
        _logger.info("%s", history[-1])
        if balanced >= best:
            best = balanced
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "history": history}, args.output)
    Path("runs").mkdir(exist_ok=True)
    Path("runs/sign_classifier_history.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
