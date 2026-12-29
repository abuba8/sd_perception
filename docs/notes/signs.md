# Traffic signs and traffic lights

Code: `perception/signs.py`, `perception/models/signnet.py`,
`training/data/gtsdb.py`, `training/data/gtsrb.py`,
`training/train_sign_detector.py`, `training/train_sign_classifier.py`,
`training/eval_signs.py`. Numbers: `reports/signs.md` and `reports/signs.json`.

## 1. The problem

A frame goes in; "stop sign, 25 px wide, at (412, 180)" comes out. That is two
questions: *where* is a sign (detection) and *which* sign is it
(classification). We answer them with two networks.

    frame -> YOLO11n, one class "traffic_sign" -> boxes
                                                   | crop, resize to 40x40
                                                   v
                                SignNet -> 43 sign names or "background"
                                                   | confidence >= 0.80 ?
                                                   v
                         stop | yield | speed_limit (km/h) | other

### Why two stages?

| | GTSDB | GTSRB |
|---|---|---|
| What | street photos with boxes | cropped signs |
| Amount here | 735 photos, ~1,200 signs | 39,209 train + 12,630 test crops |
| Good for | learning *where* | learning *which* |

A single 43-class detector would have to learn "speed limit 20" from a handful
of street examples. Splitting lets each stage learn from the dataset that is
rich in what it needs. It also lets us replace one stage without retraining the
other, and it gives a second opinion: a false box from stage 1 can still be
rejected by stage 2. The price is that errors multiply. If stage 1 finds a
fraction r of the signs and stage 2 names a fraction a of those correctly, only
r * a come out right, and stage 2 can never recover a sign stage 1 missed.

## 2. The data, and what was wrong with it

Both datasets come from Bochum, Germany. Their official host was not reachable
from the build machine, so we used the copy in
github.com/yashanksingh/Traffic-Sign-Recognition.

**GTSRB** was fine. We verified 39,209 and 12,630 images, 1,307 tracks, and by
looking at one picture per class that ids match the official list (0 = 20 km/h,
13 = yield, 14 = stop). The trap is that listing class *folders* gives 0, 1, 10,
11, 12, ... A model trained on folder positions calls class 10 "2". `read_crops`
takes the id from the CSV instead.

**GTSDB** was damaged. The README of the export admits to "Resize to 416x416
(Stretch)" and "Random rotation of between -15 and +15 degrees". So every photo
was squashed from 1360x800 to a square, and every training photo was replaced by
two tilted copies with black corners and loosened boxes.

### Undoing the rotation (`estimate_rotation`)

A square rotated by angle t about its centre covers the pixels where

    max(|u|, |v|) < side/2,   u = x cos t + y sin t,   v = -x sin t + y cos t

For each candidate t (every 0.25 degrees) we therefore know where the photo's
border must be. The right t has only black outside and the largest brightness
jump across the border. A photo with no such border is left alone.

### Undoing the loosened boxes (`unrotate_box`)

Rotating a w0 x h0 box and drawing an upright box around it gives

    w = w0 c + h0 s        h = w0 s + h0 c        (c = cos|t|, s = sin|t|)

Two equations, two unknowns:

    w0 = (w c - h s) / (c^2 - s^2)      h0 = (h c - w s) / (c^2 - s^2)

This is well behaved below 45 degrees, where c^2 = s^2 and it would blow up.

**How do we know it worked?** Each photo has two copies with different random
angles. Undoing both must give the same box. The median of the largest
coordinate difference was 1 px at 832 px width. That is a check with no human
labels involved, and it is the most convincing evidence we have.

`restore_photo` then does rotation and un-squashing in a single resampling
(resampling twice blurs twice) and averages both copies. Averaging also fills
most black corners, because the copies lack different corners.

What is lost for good: resolution. Photos come back at 832x490, and
horizontally they hold only 416 px of information.

### Splits without leakage

*Leakage* means that the held-out set contains something the model has
effectively seen. Three kinds were relevant:

1. **GTSRB tracks.** ~30 consecutive frames of one physical sign. A random split
   puts frame 12 in train and frame 13 in validation. `split_by_track` keeps a
   track on one side (1,149 tracks train, 158 validation).
2. **Copies in GTSDB.** Both copies of a photo are merged into one.
3. **Near-duplicates in GTSDB.** Some photos were taken a moment apart.
   `drop_cross_split_duplicates` compares 26x16 grey thumbnails by correlation
   and removed 10 training/validation photos that resembled a held-out one.

A mistake worth remembering: file names like `100_jpg.rf.<a>` and
`100_jpg.rf.<b>` first looked like copies leaking across the export's folders.
They are different photos: GTSDB numbers its train and test folders separately
and the export merged them. Looking at the pictures settled it.

A caveat that remains: GTSDB and GTSRB come from the same drives, so a physical
sign in a GTSDB test photo may also be in the GTSRB training crops. Stage 2's
headline number uses the official GTSRB test set, which has no such issue.

Final split: 539 training photos (884 signs), 69 validation (113), 117 test (190).

## 3. Stage 1: the detector

### YOLO in five sentences

The network turns the image into three grids of features with strides 8, 16 and
32 px. Every grid cell predicts a score per class and the distances from itself
to the four sides of a box. Training assigns each true box to the few cells
that match it best and applies a classification loss there (binary
cross-entropy) and box losses: 1 - CIoU, plus a "distribution focal loss" that
treats each side's distance as a small histogram. At run time many cells fire
for one object, so non-maximum suppression keeps the best box and deletes those
overlapping it by more than an IoU of 0.5. IoU = area of overlap / area of union.

### Why tiles?

An object smaller than a stride-8 cell leaves almost no trace. Shrinking a
832 px photo to 416 px turns a 24 px sign into 12 px. `cut_tile` instead cuts
416x416 windows at a random zoom (0.6-1.6 in the code, 0.85-1.6 for the shipped
weights, see section 5b): the sign keeps its pixels, and a step costs
only (416*416)/(832*490) = 42% of a whole photo. YOLO is fully convolutional, so
a network trained on tiles runs on whole frames.

A sign cut by the tile edge is a dilemma: labelling a sliver teaches nonsense,
leaving it unlabelled teaches "signs are background". Below 60% visible we paint
it grey.

### Why paste signs?

GTSDB holds only a handful of stop signs, and the stop sign is the one the car
must not miss. `paste_sign` cuts signs out of GTSRB *training* crops with a mask
of the true shape (octagon, triangle, diamond, circle) and blends them into the
tiles. 1,617 tiles got 1,208 pasted signs, half of them stop / yield / speed
limit. Both ingredients are real photos, only the combination is synthetic. The
mask is drawn 8x too large and shrunk, which gives soft edges; a hard edge would
be a give-away that the network could learn instead of the sign.

### Labels were loose

Looking at cropped boxes showed they are ~20-25% wider than the sign, by a
varying amount, as if drawn by hand. Pasted signs have exact boxes. Training
labels are shrunk by `LABEL_SHRINK = 0.88` to make the two agree better.
Validation and test labels are untouched, so mAP at strict IoU is held down by
label looseness as well as by the model.

## 4. Stage 2: SignNet

| layer | output | receptive field |
|---|---|---|
| conv 3x3, 24 | 40x40 | 3 |
| conv 3x3, stride 2, 32 | 20x20 | 5 |
| conv 3x3, 48 | 20x20 | 9 |
| max pool | 10x10 | 11 |
| conv 3x3, 96 | 10x10 | 19 |
| conv 3x3, 96 | 10x10 | 27 |
| max pool | 5x5 | 31 |
| conv 3x3, 128 | 5x5 | 47 |
| mean over 5x5, linear | 44 | whole image |

Receptive field: each 3x3 layer adds 2 * (product of the strides so far). The
last layer sees 47 px, more than the 40 px input, so each of the 25 final cells
can judge the entire sign. 262,916 weights, about 1 MB.

**Loss.** Softmax turns logits z into probabilities p_i = e^{z_i} / sum e^{z_j};
cross-entropy is -log p_true. Its gradient with respect to z is simply p - y.

**Augmentation (`random_view`)** imitates what happens at run time: a loose or
shifted box, a leaning pole, a sign only 11 px wide, bad exposure, colour cast,
noise. There is no horizontal flip: it turns "keep left" into "keep right" while
the label stays "keep left". (The detector may flip: a mirrored sign is still
"a sign".)

**Class imbalance.** Classes have 180 to 2,000 crops. We sample with weight
1/sqrt(count), a compromise between ignoring rare classes and memorising them.

### Teaching it to say "I don't know"

Softmax always sums to 1, so a 43-class network must call a tail light *some*
sign. Two defences:

* **A 44th "background" class**, trained on real sign-free squares cut from
  GTSDB training photos.
* **A threshold.** Below 0.80 the sign is reported as `other / "Unknown sign"`,
  which the controller ignores.

The asymmetry behind it: a missed sign is usually seen again in the next frame,
a wrong speed limit makes the car do something wrong.

## 5. Traffic lights without a network

`classify_light_state` splits the box into three cells. A pixel "glows" if it is
bright and colourful. A colour's score is its glow in its own cell minus the
mean glow in the other two:

    score(red) = glow_red(top) - [glow_red(middle) + glow_red(bottom)] / 2

The subtraction cancels colour that is spread over the whole box, such as a
yellow housing or trees behind the light. Weak or contradictory evidence gives
"unknown". Red and yellow together count as red, as in Germany.

Synthetic lights were perfect with the first limits (V > 110), and real ones
were mostly "unknown". Printing the HSV of real lamps explained it: distant red
lamps have V around 90, and over-exposed green lamps are nearly white (S around
40). Lowering the limits fixed most of that. **A test on synthetic images only
tells you that the code does what you imagined.**

## 5b. Seeing farther, and what version 2 changed

The controller needs a stop sign about 35 m ahead, where it is only 10-14 px
wide in a 640x480 frame. Three measures were considered. All choices were made
on validation photos.

**Enlarging the input (kept).** Feeding the same 640 px photo at 1280 px raised
recall on real signs under 18 px from 0.34 to 0.69. Enlarging adds no
information, but it moves a small sign onto more cells of the stride-8 grid.
Four times the pixels costs four times the work, so `find_boxes` enlarges only
`FAR_WINDOW`, the band around the horizon where distant signs appear. Boxes cut
by the window's edge are dropped (`touches_edge`), and a sign seen in both looks
is kept once (`merge_boxes`). Signs outside the band gain nothing: over whole
validation photos recall rose only from 0.71 to 0.76.

**Hard-negative mining (kept).** Random background squares are mostly sky and
road, which are too easy. `mine_negatives` runs the detector on training photos
and saves its false alarms: motorway symbols, parking signs, tail lights,
graffiti. Crops the first classifier was at least 90% sure about are left out,
because some "false alarms" are real signs the annotators missed. Each mined
crop is shown 4 times. This retrained classifier is "v2", and it is shipped.

| Validation, far look on, conf 0.35 | v1 | v2 |
|---|---|---|
| Pasted signs 10-12 px named right (120) | 0.75 | 0.90 |
| Pasted signs 13-16 px named right (120) | 0.85 | 0.97 |
| Real signs found and not rejected (113) | 0.76 | 0.69 |
| Wrong boxes surviving stage 2, per photo | 0.17 | 0.09 |

v2 is not better at everything: it halves the false alarms but rejects more real
signs, nearly all of them small, dark or blurred. We accept that because a
nearby sign is seen in many frames.

**More detector training (stopped).** A second detector run, with tiles at zoom
0.6-1.6 and pasted signs from 10 px, was stopped because an epoch took 26 min on
the shared CPU. The shipped detector is the 6-epoch one. `--make-tiles` already
uses the new ranges, so retraining will not give identical weights.

## 6. Bugs we actually hit

| Symptom | Cause | Fix |
|---|---|---|
| Restoring GTSDB took > 2 min and was killed | the border-distance map was recomputed for 125 angles on each of 1,123 images | `lru_cache` on `_border_distance` |
| Detector training vanished in epoch 1 | the kernel's out-of-memory killer: batch 16 on a machine shared with five other jobs; no checkpoint existed yet | batch 8, `workers=0`, a checkpoint every epoch, `--resume` |
| mAP50 0.57 in the training log, 0.85 in the test | ultralytics' closing validation shrinks whole photos to the 416 px tile size | evaluate at 832 px in `eval_signs` |
| Real traffic lights "unknown" | limits tuned on synthetic lamps | measure real lamps, see section 5 |
| Yellow lamp read as red | its orange rim reached the top cell and triggered the red+yellow rule | red must have at least 0.4x the yellow score |
| Yellow housings read as a yellow lamp | sunlit yellow paint passes a "colourful" test | higher brightness bar for yellow |
| `training/data/*.py` missing from `git status` | `.gitignore` has `data/`, which matches any folder of that name | `git add -f`, or anchor the rule as `/data/` |

## 7. Tuning knobs

| Knob | Up means |
|---|---|
| `SignPerception(conf=0.35)` | fewer false boxes, more missed signs |
| `SignPerception(imgsz=None)` | default: frame width clipped to 640-960. Larger finds smaller signs; cost grows with its square |
| `MIN_CLASS_CONFIDENCE = 0.80` | fewer wrong names, more "Unknown sign" |
| `MIN_READABLE_PX = 9` | names only nearer signs |
| `look_far=True`, `FAR_WINDOW`, `FAR_ZOOM` | a bigger window or zoom finds more distant signs and costs more time |
| `CROP_PADDING = 1.05` | must stay inside the range `random_view` trains on |
| `--tiles-per-photo`, `--epochs` | better detector if you have a GPU |
| `--paste-probability` | more rare signs, less natural context |

## 8. Interview questions

**Why not one 43-class YOLO?** Too few street examples per class; see section 1.

**What is the main weakness of two stages?** Errors multiply, and stage 2 cannot
recover what stage 1 missed. Its input must also look like its training crops,
hence the box jitter.

**Your validation accuracy is 99.9% but the test set gives 95%. First suspicion?**
Leakage: near-identical frames of one track on both sides of the split.

**Why not flip images horizontally?** For the classifier it changes the meaning
of arrows and digits but not the label. For a one-class detector it is harmless.

**Accuracy or balanced accuracy?** Accuracy is dominated by common classes.
Balanced accuracy averages per-class recall, so a rare class that fails shows up.

**Is softmax confidence a probability of being right?** Not by itself; networks
are often over-confident, above all on inputs unlike the training data. That is
why we also have a background class and measure accuracy among answered crops
instead of trusting the 0.80.

**What does mAP50 measure?** Sort detections by confidence, call one correct if
its IoU with an unused true box is at least 0.5, trace precision against recall
and take the area under that curve. mAP50-95 averages over IoU 0.5 to 0.95 and
so rewards exact boxes; with loose labels it is hard to interpret.

**Why does a small sign suffer from input shrinking more than a car?** Detection
needs some features on a stride-8 grid. A 200 px car survives halving; a 16 px
sign goes from two cells to one.

**How would you verify a data repair without ground truth?** Find redundancy.
Here two copies with independent rotations had to agree after the repair.

**Would this work in the US?** Stop signs yes in principle, since they look
alike. US speed limits are white rectangles that are not in GTSRB; the network
has never seen one. You would need US data such as LISA or Mapillary.
