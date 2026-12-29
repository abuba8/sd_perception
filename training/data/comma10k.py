"""comma10k: real dashcam frames with hand-drawn segmentation masks.

https://github.com/commaai/comma10k (MIT). About 10k frames of 1164x874 pixels
from hundreds of cars, each with a colour-coded mask of five classes.

This module does three jobs:

1. **Split** (`split_names`). Upstream's convention is that files ending in
   ``9.png`` are validation. Frames from one drive look alike, so a drive that
   appears in validation is also removed from training here.
2. **Download** (`python -m training.data.comma10k`). Full-size PNGs are ~560 KB
   each; we keep a 640x480 JPEG and two label images per frame. The command is
   resumable: finished frames are skipped.
3. **Load and augment** (`Comma10kDataset`).

Why two label images? A lane line 60 m away is two or three source pixels wide.
Picking one source pixel per target pixel ("nearest") drops such lines at
random. We store the *fraction* of each target pixel that was painted (area
averaging) and train the lane head on that soft value, so no line vanishes.

Default command (about 5000 training and 500 validation frames, ~3 GB)::

    python -m training.data.comma10k --train 5000 --val 500
"""

from __future__ import annotations

import argparse
import random
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from torch.utils.data import Dataset, Sampler

from perception.types import SEG_EGO, SEG_LANE, SEG_MOVABLE, SEG_ROAD, SEG_UNDRIVABLE
from perception.utils import get_logger

_logger = get_logger(__name__)

REPO_URL = "https://github.com/commaai/comma10k"
RAW_URL = "https://raw.githubusercontent.com/commaai/comma10k/master"
DEFAULT_ROOT = Path("datasets/comma10k_640")
STORE_SIZE = (640, 480)          # (width, height); the source is 4:3 as well
MAX_CONNECTIONS = 8

# Mask colours as hex RGB, exactly as they appear in the PNG files.
MASK_COLOURS: dict[int, int] = {
    0x402020: SEG_ROAD,
    0xFF0000: SEG_LANE,
    0x808060: SEG_UNDRIVABLE,
    0x00FF66: SEG_MOVABLE,
    0xCC00FF: SEG_EGO,
}
NUM_CLASSES = 5
# A stored pixel is labelled "lane" when at least this share of it was painted.
# 0.5 would be the plain majority vote, and would delete thin distant lines.
LANE_VOTE = 0.35


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def route_of(name: str) -> str:
    """Drive id of a file named ``<index>_<car>_<date>_<segment>_<frame>.png``."""
    _, car, date = name.split("_")[:3]
    return f"{car}_{date}"


def car_of(name: str) -> str:
    """Id of the car (camera) that recorded a file."""
    return name.split("_")[1]


def split_names(names: list[str]) -> tuple[list[str], list[str]]:
    """Return ``(train, val)`` file names with no drive present in both."""
    val = sorted(n for n in names if n.endswith("9.png"))
    val_routes = {route_of(n) for n in val}
    train = sorted(n for n in names
                   if not n.endswith("9.png") and route_of(n) not in val_routes)
    return train, val


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #
def decode_mask(mask_bgr: np.ndarray) -> np.ndarray:
    """Turn a colour mask into class ids. Unknown colours raise ``ValueError``."""
    channels = mask_bgr.astype(np.uint32)
    code = (channels[..., 2] << 16) | (channels[..., 1] << 8) | channels[..., 0]
    ids = np.full(code.shape, 255, np.uint8)
    for colour, class_id in MASK_COLOURS.items():
        ids[code == colour] = class_id
    if (ids == 255).any():
        raise ValueError(f"unknown mask colours in {(ids == 255).sum()} pixels")
    return ids


def shrink_mask(ids: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Downscale class ids by area voting; return ``(ids, lane_coverage)``.

    ``lane_coverage`` is uint8, 255 = the whole target pixel was lane paint.
    """
    shares = np.stack([
        cv2.resize((ids == c).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        for c in range(NUM_CLASSES)
    ])
    small = shares.argmax(axis=0).astype(np.uint8)
    small[shares[SEG_LANE] >= LANE_VOTE] = SEG_LANE
    coverage = np.round(shares[SEG_LANE] * 255.0).astype(np.uint8)
    return small, coverage


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def list_remote_names(clone_dir: Path) -> list[str]:
    """List every frame using a clone that holds file names but no file contents."""
    if not (clone_dir / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                        "--no-checkout", REPO_URL, str(clone_dir)], check=True)
    listing = subprocess.run(
        ["git", "-C", str(clone_dir), "ls-tree", "-r", "--name-only", "HEAD", "imgs"],
        check=True, capture_output=True, text=True).stdout
    return [Path(line).name for line in listing.splitlines()]


def _get_image(session: requests.Session, path: str) -> np.ndarray:
    response = session.get(f"{RAW_URL}/{path}", timeout=30)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{path} is not a readable image")
    return image


def _paths(root: Path, name: str) -> tuple[Path, Path, Path]:
    stem = Path(name).stem
    return (root / "images" / f"{stem}.jpg", root / "labels" / f"{stem}.png",
            root / "lanes" / f"{stem}.png")


def _fetch_one(session: requests.Session, root: Path, name: str) -> bool:
    """Download, shrink and store one frame. Returns False if it failed."""
    image_path, label_path, lane_path = _paths(root, name)
    if image_path.exists():
        return True
    for attempt in range(3):
        try:
            frame = _get_image(session, f"imgs/{name}")
            ids = decode_mask(_get_image(session, f"masks/{name}"))
            break
        except (requests.RequestException, ValueError) as error:
            _logger.warning("%s, attempt %d: %s", name, attempt + 1, error)
            time.sleep(2.0 ** attempt)
    else:
        return False
    if frame.shape[:2] != ids.shape:
        _logger.warning("%s: image and mask sizes differ, skipped", name)
        return False
    label, coverage = shrink_mask(ids, STORE_SIZE)
    small = cv2.resize(frame, STORE_SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(label_path), label)
    cv2.imwrite(str(lane_path), coverage)
    # The image goes last, through a rename: its presence marks a finished frame.
    partial = image_path.with_suffix(".partial.jpg")
    cv2.imwrite(str(partial), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    partial.rename(image_path)
    return True


def download(root: Path, clone_dir: Path, n_train: int, n_val: int, seed: int) -> None:
    """Fetch a seeded random subset of each split and write ``train/val.txt``."""
    for folder in ("images", "labels", "lanes"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    splits = dict(zip(("train", "val"), split_names(list_remote_names(clone_dir))))
    with requests.Session() as session, ThreadPoolExecutor(MAX_CONNECTIONS) as pool:
        session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=MAX_CONNECTIONS))
        for split, count in (("val", n_val), ("train", n_train)):
            names = splits[split]
            random.Random(seed).shuffle(names)   # a larger count extends a smaller one
            names = names[:count]
            started = time.time()
            done = []
            for i, ok in enumerate(pool.map(lambda n: _fetch_one(session, root, n), names)):
                if ok:
                    done.append(names[i])
                if (i + 1) % 250 == 0:
                    rate = (i + 1) / (time.time() - started)
                    _logger.info("%s %d/%d (%.1f frames/s)", split, i + 1, len(names), rate)
                    (root / f"{split}.txt").write_text("\n".join(done) + "\n")
            (root / f"{split}.txt").write_text("\n".join(done) + "\n")
            _logger.info("%s: %d of %d frames ready", split, len(done), len(names))


# --------------------------------------------------------------------------- #
# Augmentation
# --------------------------------------------------------------------------- #
def random_window(rng: random.Random, crop_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    """Pick the source window ``(x, y, w, h)`` that will be resized to the crop.

    The zoom runs from "whole frame width fills the crop" to 1.8x closer. Zoom
    imitates cameras with a longer lens, and gives distant lanes more pixels.
    """
    src_w, src_h = STORE_SIZE
    crop_h, crop_w = crop_hw
    widest = min(src_w, src_h * crop_w / crop_h)
    w = widest / rng.uniform(1.0, 1.8) if rng.random() < 0.7 else widest
    h = w * crop_h / crop_w
    x = rng.uniform(0, src_w - w)
    y = rng.uniform(0, src_h - h)
    return int(x), int(y), int(w), int(h)


def _cast_shadow(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Darken one side of a random line, like a building or a tree does."""
    h, w = image.shape[:2]
    x_top, x_bottom = rng.uniform(0, w), rng.uniform(0, w)
    side = 0 if rng.random() < 0.5 else w
    polygon = np.array([[side, 0], [x_top, 0], [x_bottom, h], [side, h]], np.int32)
    shade = np.full((h, w), 255, np.uint8)
    cv2.fillPoly(shade, [polygon], int(255 * rng.uniform(0.4, 0.8)))
    return cv2.multiply(image, cv2.merge([shade] * 3), scale=1 / 255.0)


def jitter_colours(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Change how the picture looks without moving any pixel."""
    # Brightness, contrast and gamma collapse into a single 256-entry table.
    # Night frames are only made brighter: darker ones would hold no information.
    x = np.arange(256, dtype=np.float32) / 255.0
    darkest = 0.5 if image.mean() > 70 else 0.0
    curve = x ** np.exp(rng.uniform(-0.5, darkest))
    curve = (curve - 0.5) * rng.uniform(0.65, 1.4) + 0.5 + rng.uniform(-0.12, 0.12)
    tints = [rng.uniform(0.9, 1.1) for _ in range(3)]     # white balance
    table = np.stack([curve * t for t in tints], axis=1)
    table = (np.clip(table, 0, 1) * 255).astype(np.uint8).reshape(256, 1, 3)
    image = cv2.LUT(image, table)

    if rng.random() < 0.5:                                # saturation and hue
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        hue = cv2.add(hue, rng.randint(0, 8)) % 180
        sat = cv2.convertScaleAbs(sat, alpha=rng.uniform(0.4, 1.8))
        image = cv2.cvtColor(cv2.merge([hue, sat, val]), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.1:
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.25:
        image = _cast_shadow(image, rng)
    if rng.random() < 0.25:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.5))
    if rng.random() < 0.25:
        noise = np.empty(image.shape, np.int16)
        cv2.randn(noise, 0, rng.uniform(3, 14))
        image = cv2.add(image, noise, dtype=cv2.CV_8U)
    return image


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
Sample = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class Comma10kDataset(Dataset):
    """Yields ``(image, class_ids, lane_coverage)``.

    ``image`` is a uint8 RGB tensor (3, H, W): the network normalises it itself,
    so training and inference cannot disagree on the constants. Items are
    addressed by ``(index, crop_hw, seed)``, so that a whole batch can share one
    crop shape and every epoch is reproducible; a plain ``index`` gives the full
    frame resized to ``eval_hw`` without augmentation.
    """

    def __init__(self, root: Path | str, split: str,
                 eval_hw: tuple[int, int] = (384, 512)) -> None:
        self.root = Path(root)
        self.names = (self.root / f"{split}.txt").read_text().split()
        self.eval_hw = eval_hw

    def __len__(self) -> int:
        return len(self.names)

    def load(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read the stored BGR frame, class ids and lane coverage."""
        image, label, lane = _paths(self.root, self.names[index])
        return (cv2.imread(str(image)), cv2.imread(str(label), cv2.IMREAD_GRAYSCALE),
                cv2.imread(str(lane), cv2.IMREAD_GRAYSCALE))

    def __getitem__(self, key: int | tuple[int, tuple[int, int], int]) -> Sample:
        augment = isinstance(key, tuple)
        index, crop_hw, seed = key if augment else (key, self.eval_hw, 0)
        image, label, lane = self.load(index)
        if augment:
            rng = random.Random(seed)
            cv2.setRNGSeed(seed & 0x7FFFFFFF)
            x, y, w, h = random_window(rng, crop_hw)
            image, label, lane = (a[y:y + h, x:x + w] for a in (image, label, lane))
        image, label, lane = resize_sample(image, label, lane, crop_hw)
        if augment:
            if rng.random() < 0.5:
                image, label, lane = (cv2.flip(a, 1) for a in (image, label, lane))
            image = jitter_colours(image, rng)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return (torch.from_numpy(rgb).permute(2, 0, 1).contiguous(),
                torch.from_numpy(label.astype(np.int64)),
                torch.from_numpy(lane.astype(np.float32) / 255.0))


def resize_sample(image: np.ndarray, label: np.ndarray, lane: np.ndarray,
                  hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize a frame with its labels, keeping thin lane lines in both labels."""
    size = (hw[1], hw[0])
    if image.shape[:2] == hw:
        return image, label, lane
    method = cv2.INTER_AREA if image.shape[1] > size[0] else cv2.INTER_LINEAR
    lane = cv2.resize(lane, size, interpolation=method)
    label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST).copy()
    label[lane >= LANE_VOTE * 255] = SEG_LANE
    return cv2.resize(image, size, interpolation=method), label, lane


class CropBatchSampler(Sampler):
    """Shuffles the data and gives every batch one crop shape from ``shapes``.

    Networks accept any input size, but only behave well at shapes they have
    seen. Mixing 4:3 and 16:9 crops prepares the model for both kinds of camera.
    """

    def __init__(self, n_items: int, batch_size: int, shapes: list[tuple[int, int]],
                 seed: int = 0) -> None:
        self.n_items, self.batch_size, self.shapes = n_items, batch_size, shapes
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.n_items // self.batch_size

    def __iter__(self) -> Iterator[list[tuple[int, tuple[int, int], int]]]:
        order = list(range(self.n_items))
        self.rng.shuffle(order)
        for b in range(len(self)):
            shape = self.rng.choice(self.shapes)
            indices = order[b * self.batch_size:(b + 1) * self.batch_size]
            yield [(i, shape, self.rng.getrandbits(32)) for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a downscaled comma10k subset.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--clone", type=Path, default=Path("datasets/comma10k"),
                        help="file-name-only clone of comma10k (created if missing)")
    parser.add_argument("--train", type=int, default=5000)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    download(args.root, args.clone, args.train, args.val, args.seed)


if __name__ == "__main__":
    main()
