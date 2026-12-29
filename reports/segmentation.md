# Segmentation model report

`weights/segmentation.pt` (13.5 MB, float16): ResNet-18-D encoder, five-class
head and lane-marking head. Raw numbers: `segmentation.json`.

## Data
comma10k (real dashcam frames, MIT), stored at 640x480. 5000 training frames from
680 cars, 500 validation frames from 239 cars, both seeded random subsets of the
official split. No drive occurs in both sets (checked: 0 shared). Cars do.
No game images and no Udacity images were used for training.

## Training
Batch 8, crops 256x448 and 320x448, AdamW, one CPU thread, bfloat16, weight
averaging. About 25,700 crops in total, 89 minutes of wall time in **three runs**,
because the machine was shared and one run was interrupted:

| run | frames | steps | minutes | peak LR | early layers |
|---|---|---|---|---|---|
| first checkpoint | 1750 | 210 | 14.5 | 2e-3 | trained |
| main (planned 66 min, interrupted; last checkpoint kept) | 5000 | 1278 | 46.9 | 2e-3 | frozen |
| finish | 5000 | 1729 | 28.1 | 1e-3 | frozen |

Each run started from the previous one with a new warm-up and cosine curve; the
second never reached its low-rate end. One uninterrupted
`python -m training.train_segmentation --minutes 90` is the closest single command;
it has not been run, so its result may differ.

## Results: 500 held-out frames, 640x480 labels, network input 512x384

| | all (500) | day (388) | night (112) | cars not in training (14) |
|---|---|---|---|---|
| mean IoU | **0.802** | 0.807 | 0.776 | 0.769 |
| lane head IoU | **0.648** | 0.645 | 0.658 | 0.505 |
| lane head F1, 3 px tolerance | **0.912** | 0.910 | 0.918 | 0.787 |
| lane precision / recall | 0.930 / 0.894 | 0.933 / 0.888 | 0.921 / 0.915 | 0.915 / 0.690 |

IoU per class (all): road 0.874, lane marking 0.469, undrivable 0.959, movable
0.748, ego car 0.961. The dedicated lane head reaches 0.648 on the lane class where
the five-class head gets 0.469: use `lane_prob`, not `class_map`, for lanes.

- "Night" means a mean grey level below 50.
- F1 is flat (0.909-0.912) for thresholds 0.3 to 0.7, so 0.5 is a safe choice.
- `--input-width 640`: mean IoU 0.815, lane IoU 0.657, F1 0.916, for 56% more pixels.
- Per frame (429 frames with enough paint): median F1 0.947; 10% of frames are below 0.7.

## Speed
The machine was shared with other jobs, so wall times are upper bounds.

| frame | threads | wall, median | CPU time, median |
|---|---|---|---|
| 640x480 | 1 | 140 ms | 71 ms |
| 1280x720 | 1 | 111 ms | 55 ms |
| 640x480 | 2, on the overloaded machine | 2088 ms | 1031 ms |

An idle 2-core machine was not available, so **the target of 100 ms on two threads
is not verified**. The last row is a real trap, see the notes: with more busy threads
than cores, use one thread.

## Pictures (yellow: lane head; blue: road; green: movable; purple: ego car)
- `segmentation_val.jpg`: nine evenly spaced validation frames, not chosen by quality.
- `segmentation_hard.jpg`: each case shown as frame, prediction, label. The top four
  are among the worst frames, the bottom two are typical night frames.
- `segmentation_highway.jpg`: Udacity highway video, a camera never trained on. There are
  no labels for it: judged by eye only.

## Known weaknesses
- Worn or low-contrast paint is missed, mostly in shade and on pale concrete.
- Recall is lower for cars absent from training (0.69), though 14 frames prove little.
- Stop lines and crosswalks are not detected: comma10k labels them as road.
- Guard-rails and barrier tops are sometimes marked movable, and reflections or dark
  corners sometimes ego car.
- On a camera without a visible bonnet, the bottom strip can still be called ego car.
