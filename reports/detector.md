# Road-user detector

YOLO11n (2.6 M parameters, 5.5 MB) fine-tuned on real photos. Classes: car
(with vans), truck (lorries, buses, trams), pedestrian, cyclist, traffic light.
Raw numbers: `detector.json`, `detector_blend.json`. Explanation:
`docs/notes/detector.md`.

## Result

AP50 on test images that were used for nothing else. "Stock" is YOLO11n trained
on COCO, with its classes mapped to ours and riders merged with their bicycles.

| Test set | Images | Labels | Stock | Ours |
|---|---|---|---|---|
| KITTI, German roads | 3297 | human | 0.343 | **0.447** |
| VOC2007, ordinary photos | 1186 | human | 0.821 | **0.849** |
| comma10k, US dash cams | 250 | teacher network | 0.797 | **0.878** |
| coco128 half | 64 | human | **0.589** | 0.464 |

Means cover classes with at least 20 objects. Per class (objects, stock -> ours):

| Class | KITTI | VOC | comma10k (teacher) | coco128 |
|---|---|---|---|---|
| car | 14018: 0.730 -> 0.836 | 552: 0.790 -> 0.875 | 622: 0.888 -> 0.940 | 25: 0.327 -> 0.204 |
| truck | 782: 0.225 -> 0.333 | 228: 0.894 -> 0.826 | 17: 0.918 -> 0.892 | 12: 0.614 -> 0.423 |
| pedestrian | 2118: 0.349 -> 0.467 | 1868: 0.854 -> 0.847 | 6: 0.367 -> 0.365 | 113: 0.850 -> 0.724 |
| cyclist | 784: 0.067 -> 0.152 | 170: 0.746 -> 0.846 | 1: - | 1: - |
| traffic light | not labelled | not labelled | 115: 0.707 -> 0.817 | 13: 0.228 -> 0.076 |

At the default threshold (0.35) on KITTI: precision 0.525 -> 0.697, recall
0.369 -> 0.410. KITTI is hard at `imgsz=640`, because its 1242-pixel frames are
halved. At 864 (472 dev images) the means are 0.355 -> 0.461.

**The coco128 drop is real.** Our network is worse than stock on COCO-style
photos. Two things soften it: stock YOLO11 was *trained* on these images, and 64
images are few. VOC, 18 times larger and new to the stock model, shows a small
gain overall, but trucks lose there too (0.894 -> 0.826). In coco128 our network
found none of the 13 traffic lights at the 0.35 threshold (stock found 2).

## Traffic lights far away

comma10k test images, lights found by height in pixels (IoU >= 0.3), shipped
weights. The zoomed pass looks again at an enlarged window around the horizon.

| Setting | < 10 px | 10-20 px | > 20 px | Precision |
|---|---|---|---|---|
| full frame, 0.35 | 6 / 12 | 33 / 61 | 33 / 42 | 0.972 |
| full frame, 0.25 | 8 / 12 | 40 / 61 | 34 / 42 | 0.963 |
| zoom, 0.35 | 7 / 12 | 45 / 61 | 33 / 42 | 0.976 |
| **zoom, 0.25 (default)** | 8 / 12 | 49 / 61 | 34 / 42 | 0.935 |
| zoom, 0.15 | 9 / 12 | 55 / 61 | 36 / 42 | 0.872 |

The default was chosen on the 150 dev images, where it found 24 of 34 lights of
10-20 px at precision 0.80; 0.35 found 20 (0.97) and 0.15 found 28 (0.73).

**These labels come from a network, not from people.** YOLO11s labelled both the
comma10k training images and this test. The table measures agreement with
YOLO11s. Lights it missed are invisible here, and copying its mistakes scores
as success. We have no human-labelled test for lights beyond coco128's 13.

## Training

| | |
|---|---|
| Tiles (640x480) | 4472: KITTI 1408 (1400 frames, two crops each), comma10k 2000, VOC2007 train 1000, coco128 64 |
| Labels | human for KITTI, VOC, coco128; YOLO11s for comma10k and for lights everywhere except coco128 |
| Schedule | 4 epochs, batch 8, AdamW, learning rate 2e-4 to 1e-5 (cosine), layers 0-4 frozen |
| Augmentation | mirror, zoom +-30 %, shift, colour |
| Time | 71 min on one CPU thread, bfloat16 |
| Final step | 0.4 x stock weights + 0.6 x fine-tuned weights |

Splits: KITTI uses the sequence-disjoint 3712/3769 split, not the archive's
random one. Every 8th KITTI and VOC val image, and the first 150 comma10k val
images, form *dev*; the rest is *test*. KITTI dev and test frames may share a
drive. Nothing was trained on game images.

### Blend factor, chosen on dev (mean AP50)

| Share of fine-tuned weights | KITTI | comma10k | VOC | Average |
|---|---|---|---|---|
| 0.0 | 0.316 | 0.786 | 0.590 | 0.564 |
| 0.4 | 0.414 | 0.831 | 0.844 | 0.696 |
| **0.6** | 0.422 | 0.834 | 0.848 | **0.701** |
| 0.8 | 0.423 | 0.818 | 0.821 | 0.687 |
| 1.0 | 0.422 | 0.810 | 0.786 | 0.673 |

Row 0.0 is not quite the stock model: our class layer copies COCO's truck and
bicycle rows but not bus, train and motorcycle, which costs VOC score.

### The first run failed

Four epochs on KITTI, comma10k and 64 coco128 images, without VOC, at learning
rate 4e-4. comma10k car recall rose from 0.70 to 0.85, but on coco128 pedestrian
AP50 fell from 0.850 to 0.342, truck from 0.614 to 0.022 and lights from 0.230
to 0.002. It was never shipped. The second run changed several things at once
(VOC, more comma10k, half the learning rate, lower light thresholds, blending),
so only the effect of blending has been measured on its own.

## Speed

Per 640x480 frame, 2 threads, on a 2-vCPU Xeon that was busy with other jobs.

| Setting | Median | Best |
|---|---|---|
| 640 + zoomed pass (default) | 399 ms | 248 ms |
| 640 | 200 ms | 100 ms |
| 480 | 151 ms | 76 ms |

## Known weaknesses

- Distant people and cyclists: at the default settings 4 in 10 KITTI pedestrians
  are found, and 1 in 6 cyclists.
- Parked bicycles and faces on posters still trigger false alarms.
- Pickups and large SUVs sit on the border between car and truck.
- Lights at 0.25 confidence need confirming over a few frames.
- KITTI is licensed for non-commercial use, and Ultralytics YOLO is AGPL-3.0.

## Samples

Stock left, ours right (KITTI val; Geiger et al., CC BY-NC-SA 3.0):

![KITTI](detector_kitti.jpg)

Stock above, ours below (comma10k val, MIT):

![comma10k](detector_comma10k.jpg)

## Reproduce

    python -m training.data.kitti
    python -m training.data.comma10k
    python -m training.data.voc
    python -m training.detector_teacher
    python -m training.data.detector_mix
    python -m training.train_detector
    python -m training.blend_detector
    python -m training.eval_detector --weights runs/detector.pt
    python -m training.eval_detector --weights runs/detector.pt --lights

`coco128` and the pretrained `yolo11n.pt` / `yolo11s.pt` come from the
Ultralytics assets releases (v0.0.0 and v8.3.0) and go into `datasets/coco128`
and `datasets/pretrained`. If you are happy with the result, copy
`runs/detector.pt` to `weights/detector.pt`.
