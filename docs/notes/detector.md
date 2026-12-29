# Road-user detector

Code: `perception/detector.py` (run time), `training/data/kitti.py`,
`training/data/voc.py`, `training/detector_teacher.py`,
`training/data/detector_mix.py`, `training/detector_model.py`,
`training/train_detector.py`, `training/blend_detector.py`,
`training/eval_detector.py`. Numbers: `reports/detector.md`.

## 1. The problem

A frame goes in; a list of `Detection`s comes out, each with a class, a
confidence and a box. The controller needs cars and trucks to keep its distance,
people and cyclists to brake for, and traffic lights to stop at. The classes are
the five names in `DETECTOR_CLASSES`.

Two mapping decisions, both in `ALIASES`:

- **A van is a car.** The class sets the assumed real height, from which distance
  is computed, and a van is closer to a car than to a lorry.
- **Buses and trams are trucks.** "Truck" means "big vehicle" here.

`build_class_map` matches the names stored in a checkpoint against `ALIASES`.
Stock 80-class weights and our 5-class weights therefore run through the same
code.

## 2. How YOLO works

YOLO11 is a convolutional network with three parts.

1. The **backbone** (layers 0-10) turns the image into feature maps at 1/8, 1/16
   and 1/32 of its size. Early layers respond to edges, late ones to wheels.
2. The **neck** (11-22) passes information between the scales, so a small object
   can be judged by its surroundings.
3. The **head** (23) predicts, for *every cell* of the three maps, one score per
   class and four distances to the sides of a box.

For a 640x480 image that is 80x60 + 40x30 + 20x15 = 6300 candidate boxes. A cell
at stride 8 covers 8x8 pixels. This is why a 10-pixel light is hard: it is about
one cell of evidence.

**Box distances as distributions.** Each distance is predicted as 16
probabilities p_0..p_15, and the distance is their mean, sum(i * p_i), times the
stride. A blurred edge gives a wide distribution instead of a wrong guess.

**Loss.** Training minimises three terms:

- *box*: 1 - CIoU, where IoU = overlap area / union area, plus penalties for
  distance between centres and for a different shape;
- *class*: binary cross-entropy, -[t log p + (1 - t) log(1 - p)], per class;
- *DFL*: cross-entropy that sharpens the 16-way distance distributions.

Look at the class term for a cell without a label: t = 0, so any confidence is
punished. **Whatever is not labelled is taught as background.** Most of the
design below follows from that sentence.

**NMS.** Neighbouring cells find the same car. Non-maximum suppression keeps the
most confident box and deletes others with IoU above 0.5. We run it across
classes (`agnostic_nms=True`), or one bus could come out as a bus and a truck.

## 3. Measuring it

Sort all detections by confidence. Going down the list, each one is a hit (it
overlaps a free object with IoU >= 0.5) or a miss. After each step

    precision = hits / detections so far      recall = hits / objects

Average precision (AP50) is the area under precision plotted against recall. A
worked case, also a test: hit, miss, hit with 2 objects. Precision is 1 up to
recall 0.5 and 2/3 up to recall 1, so AP is about 0.83. AP50-95 averages this
over IoU limits 0.5, 0.55, ..., 0.95 and rewards tight boxes. See `match_image`
and `average_precision`.

We score the output of `RoadUserDetector.detect`, class mapping and NMS
included, because that is what the car uses.

### Splits

KITTI frames come from video. Neighbouring frames are nearly the same picture,
so a random split tests on what was trained. The downloaded archive is split at
random: frames 000000 to 000006 all sit in its train folder. We ignore its
folders and use the 3712/3769 lists from the 3D-detection literature, in which
no sequence is on both sides.

The held-out images are divided again. *Dev* is for choices (blend factor, light
threshold); *test* is for the numbers we report. If you pick the best of five
models on the same images you report, you also pick the luckiest.

## 4. Building the training set

`training/data/detector_mix.py` writes 640x480 tiles.

| Source | Tiles | Boxes by | Why |
|---|---|---|---|
| KITTI | 1408 | people | accurate boxes, cyclists |
| comma10k | 2000 | teacher | lights, night, the camera our game imitates |
| VOC2007 | 1000 | people | large, close objects |
| coco128 | 64 | people | the same |

### The missing-label problem

KITTI has no traffic-light labels. Train on it as it is, and every light becomes
"background". The fix is **pseudo-labelling**: a larger network, YOLO11s, marks
the lights first (`detector_teacher.py`). It also labels all of comma10k, which
has no boxes at all.

A teacher is sometimes wrong, so confidence decides (`add_teacher`):

- high: use as a label;
- middling: **ignore**. The pixels are painted grey, so the network neither
  learns from them nor is punished for them;
- overlaps a human label: drop it. Humans win.

The thresholds differ by class because we looked at crops. Lights between 0.2
and 0.4 were mostly real, so lights count from 0.30. COCO calls pickups and many
SUVs "truck", often with 0.7-0.9 confidence, so a truck counts only from 0.85.

### The same size as at run time

An object of height H at distance Z covers h = f * H / Z pixels, where f is the
focal length in pixels. The game camera has f = 502. comma10k shrunk to 640x480
has about 500. KITTI has 721. We shrink KITTI by 500/721 (`KITTI_SCALE`), so a
car at 20 m has the same size in training and in use.

KITTI frames are wide strips. Padded to a square, most pixels would be grey, and
we would pay for them in every step. Instead two 640x240 crops are stacked into
one tile (`kitti_strip`).

### Riders

COCO draws a person box and a bicycle box; KITTI draws one cyclist box round
both. `merge_riders` joins a bicycle with the person who stands over it and
drops bicycles without a rider.

## 5. Fine-tuning

**Keeping the head.** Ultralytics rebuilds the class branch when the number of
classes changes, which discards what it knew. `adapt_to_road_users` keeps every
layer and cuts only the last 1x1 convolution from 80 outputs to 5, copying
COCO's rows for car, truck, person, bicycle and traffic light. Training starts
from a working detector.

**Settings.** Layers 0-4 stay frozen: edges look the same everywhere, and
skipping their gradients saves time. AdamW, learning rate 2e-4 falling to 1e-5.
Four epochs, no picking of the best epoch.

**bfloat16.** This number format keeps the range of float32 with 8 significant
bits. The CPU has special units for it. In a benchmark on 640x192 tiles a
training step took 107 ms per image, against 219 ms in float32.
`Bf16DetectionModel` uses it for the convolutions and computes the loss in
float32, because 8 bits cannot tell x = 1001 from x = 1003.

### Forgetting, and two cures

The first run learned the road and forgot the rest. On coco128, pedestrian AP50
fell from 0.85 to 0.34 and trucks to 0.02. Its training images held few objects
that fill the picture, so nothing kept those skills alive.

1. **Rehearsal.** Mix in examples of the old task: 1000 VOC images.
2. **Weight blending.** `blend_detector.py` computes

       theta(a) = (1 - a) * theta_stock + a * theta_tuned

   Averaging two networks normally gives rubbish. Here one started from the
   other, and they stay close enough for the points between them to work. On dev
   data a = 0.6 scored 0.701, the tuned network alone 0.673. It cost no training.

The second run also halved the learning rate and used more data, so we cannot
say how much rehearsal did by itself. The cure is partial: on coco128 we are
still below stock (0.464 against 0.589).

## 6. Seeing lights early

Stopping from v = 13.3 m/s (48 km/h) at 4 m/s^2 takes v^2 / 2a = 22 m, plus about
13 m for one second of reaction: 35 m, and some margin. A housing 1 m high at
45 m covers 502 / 45 = 11 pixels, about one cell.

`detect()` therefore looks twice. The second pass crops `FAR_WINDOW` (the middle
half of the width, from 10 % to 55 % of the height) and enlarges it twofold. The
same light now covers 22 pixels. Only lights are taken from this pass.
`merge_lights` drops those already found, comparing centres instead of IoU,
because on a 5-pixel-wide box one pixel of error ruins the IoU.

Lights also have their own threshold, 0.25. On the test images both changes
together raised the lights found at 10-20 px from 33 to 49 of 61, and precision
fell from 0.97 to 0.94. A single weak light should not brake the car: ask for
the same light in several frames.

## 7. Bugs we hit

**All KITTI tiles were grey, without boxes.** A drawing of the tiles showed it.
Printing one frame's size gave 65536 x 4292542531. The function read width and
height from fixed positions in the PNG header, but the archive's `.png` files
are JPEGs inside. `image_size` now lets PIL recognise the format.
*Lesson: look at the training images before training.*

**SUVs labelled "truck".** Also found by looking, minutes into a run. A sheet of
teacher crops sorted by confidence showed pickups up to 0.9. We stopped the run,
raised the truck threshold and removed double boxes; truck labels in 1000
comma10k images fell from 317 to 63.

**Two threads instead of one.** Labelling was slow on a shared machine.
Ultralytics resets torch's thread count when it sets up its predictor, so our
limit was undone. We now set it after the first call.

**A bigger teacher was not affordable.** YOLO11m needed 5 to 10 s per image on
the crowded CPU. We changed to YOLO11s.

**Blend 0 scored 0.59 on VOC, stock 0.82.** They should be equal, or so we
thought. Our head copies only COCO's *truck* row; stock detections also map bus
and train to truck, and motorcycle to cyclist. So a = 0 is a weaker model.

**A result vanished.** Two evaluations wrote the same JSON file; the later one
had read it before the earlier one finished. Use `--out` for parallel runs.

## 8. What to turn

| Knob | Effect |
|---|---|
| `conf` | higher: fewer false alarms, more misses |
| `light_conf` | 0.35 for calm, 0.15 for range; confirm over time |
| `zoom_lights` | off saves about half the detector's time, loses far lights |
| `imgsz` | 480 is faster, 864 finds more distant cars |
| `FAR_WINDOW` | move it if your camera's horizon is not near mid-frame |
| `--freeze`, `--epochs`, `--lr` | with a GPU: 0, 40, 2e-4 |
| `--alphas` | blend factors to try |
| `--teacher` | a larger YOLO gives better labels |

## 9. Questions and answers

**Why fine-tune when stock YOLO already knows cars?**
It gains on the target domain: KITTI AP50 rose from 0.343 to 0.447. COCO photos
also have no cyclist class and call a pickup a truck.

**Why not train from scratch?**
We have a few thousand images. COCO has 118,000. The pretrained features are the
larger part of what the network knows.

**What is catastrophic forgetting?**
Training only lowers the loss on the data it sees. Nothing protects other
skills, and shared weights drift. Rehearsal, freezing, small learning rates and
blending with the old weights all limit it.

**Can a student be better than its teacher?**
On the teacher's own labels you cannot tell, since they define "right". In
principle yes: errors that follow no pattern average out. Systematic errors are
copied.

**So how far can the traffic-light numbers be trusted?**
They show that small lights are found more often than before, as judged by
YOLO11s. They do not give a true recall. That needs human labels.

**Why did you not report mAP from the archive's own val folder?**
It is a random split of video frames, so near-copies of its images are in the
train folder. The score would be too high.

**Why is KITTI AP so low when people report 0.9?**
Those numbers usually come from larger inputs, longer training, and the official
protocol, which ignores far and hidden objects. Our labels lack KITTI's "don't
care" areas, so a correct detection of an unlabelled distant car is an error.

**Why does the zoomed pass help if it adds no information?**
The network has a smallest object it handles well, set by its stride of 8 and
its training data. Enlarging moves the light into that range. The pixels are the
same; the network's use of them is better.

**What does it cost?**
A second forward pass. On our busy CPU the median went from 200 to 399 ms per
frame. On a GPU it hardly matters; on a CPU you can run it every few frames.

**Which error is worse, a missed person or a false one?**
A missed one. But false alarms brake the car for nothing and can cause a
rear-end crash. So keep the detector's threshold moderate and let the tracker
demand several frames.
