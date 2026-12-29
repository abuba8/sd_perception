# Segmentation notes: finding the road and the lane lines

Files: `perception/models/segnet.py` (network), `perception/segmentation.py`
(what the car runs), `training/data/comma10k.py` (data), `training/train_segmentation.py`,
`training/eval_segmentation.py`, `tests/test_segmentation.py`.

## 1. The task

An object detector answers "which box holds a car?". Segmentation answers a
question for **every pixel**: what is it? The output is an image-sized map.

- **Semantic segmentation**: each pixel gets one of K classes. Ours are road,
  lane marking, undrivable, movable (vehicles, people) and ego car (our own
  bonnet and dashboard).
- **Lane-marking segmentation**: a yes/no question per pixel, answered as a
  probability: is this paint?

Later stages use both. `lane_prob` is projected onto the ground and fitted with
curves, which the steering controller follows. `class_map` gives free space, and
the road's shape when paint is missing.

Why not predict the lane as a few curve parameters directly? A mask is easy to
look at, makes no assumption about how many lanes there are, and has far more
training signal: each frame gives 100,000+ labelled pixels rather than a few
numbers. The price is a second step that turns pixels into curves.

## 2. From convolution to a segmentation network

**Convolution.** A 3x3 filter slides over the image and outputs one number per
position: `y[i,j] = sum_k w_k * x[i+di, j+dj]`. The same few weights are used
everywhere, so a filter that learns "bright line on dark tarmac" works at any
position. Layers stack: edges, then corners and stripes, then wheels and roads.

**Receptive field.** One 3x3 layer sees 3 pixels, two see 5. To know that a
white stripe is paint and not a fence, the network must see hundreds of pixels
around it. It gets there cheaply by halving the resolution several times: after
five halvings (stride 32), one step on the feature map is 32 image pixels.

**The conflict.** Deep, coarse features know *what*; shallow, fine features know
*where*. A lane line far away is 1-3 pixels wide and is lost at stride 32.

**Encoder-decoder with skip connections** resolves it (`SegNet.forward`):

    x = top(deepest) + global_context(deepest)
    for each finer level:
        x = smooth( upsample(x) + lateral(skip) )

`upsample(x)` brings the coarse meaning down, `lateral(skip)` (a 1x1 convolution
that matches channel counts) adds the fine position, and `smooth` (3x3) blends
them. This is the Feature Pyramid Network design. U-Net concatenates instead of
adding; adding keeps the channel count, and so the cost, constant at 64.

**Global context.** `AdaptiveAvgPool2d(1)` averages the deepest map to a single
vector: a summary such as "night, motorway". It is added at every position.

**Residual blocks** (the "Res" in ResNet): each block computes `x + f(x)`. The
gradient always has the direct path through `x`, so deep networks stay trainable.

## 3. Why these two heads on one encoder

The encoder has 6.48M of the 6.74M parameters. A second network would double the
cost; a second head adds about 0.02M parameters. The tasks also help each other:
paint lies on road, and road is bounded by paint.

The lane head differs from the semantic head in three ways, because the car
steers from it:

| | semantic head | lane head |
|---|---|---|
| resolution | 1/4 of the input | 1/2 of the input |
| extra input | none | the encoder's 1/2-resolution stem features |
| loss | weighted cross-entropy | weighted BCE + Dice, counted twice |

At 1/4 resolution a 2-pixel line is half a cell wide. That is the whole reason
for the finer stage.

## 4. Why ResNet-18-D, cut short

We measured training cost before choosing (one thread, 288x512 images, encoder
only, milliseconds per image, forward and backward):

| encoder | float32 | bfloat16 |
|---|---|---|
| MobileNetV3-Large | 199 | 365 |
| EfficientNet-Lite0 | 383 | 847 |
| RegNetY-800MF | 341 | 205 |
| ResNet-18 | 354 | **131** |

The machine was shared, so treat these as rough, but the ranking is clear and
surprising: the "mobile" networks are the slow ones. They save multiplications
with *depthwise* convolutions. This CPU has AMX, a unit that multiplies small
matrices of 16-bit numbers; ordinary convolutions map onto it, depthwise ones do
not. **Fewer operations is not the same as faster. Measure on your hardware.**

- The "-D" variant replaces the 7x7 first layer by three 3x3 layers and pools
  before downsampling shortcuts, so less fine detail is lost early.
- `self.encoder.layer4[:1]` drops the last residual block, 4.7M of the 11.2M
  encoder weights. The file is 13.5 MB instead of about 23 MB.

**bfloat16** is a 16-bit float with the 8-bit exponent of float32 and a 7-bit
mantissa: the same range, about 2-3 significant digits. Unlike float16 it does
not underflow small gradients, so no loss scaling is needed. `autocast_for`
turns it on for CUDA and for CPUs with AMX, and leaves other CPUs and Apple's
MPS at float32, where it would be slower.

**Transfer learning.** The encoder starts from ImageNet weights and is
*fine-tuned*. The effect is dramatic: after 99 steps (792 crops) the network
already scored 0.70 mean IoU on a 60-frame check. Two consequences in the code:

- `build_optimizer` gives the encoder a 4x lower learning rate than the new decoder;
  large steps would destroy what it knows.
- `early_layers` (stem and first stage) are frozen in the main run. They
  work on the largest feature maps, so back-propagating through them is costly:
  freezing them cut the measured step from 162 to 119 ms of CPU per image. Their batch norms are
  put in `eval()` mode too, otherwise the running statistics would still move.

## 5. The data: comma10k

9,888 real dashcam frames (1164x874) with hand-drawn masks, MIT licence.

**Splitting without leakage.** Upstream's rule: names ending in `9.png` are
validation. But names contain the drive: `<index>_<car>_<date>_<segment>_<frame>.png`.
Of the 977 validation frames, **146 come from a drive that also has training
frames**: nearly the same road and light, sometimes seconds apart. `split_names`
removes such drives from training, so validation measures new drives. The same
*cars* do appear on both sides; the report therefore also scores the
"unseen_cars" slice separately.

**Shrinking labels without erasing lines.** Frames are stored at 640x480. If you
shrink a label image by "nearest", every output pixel copies one input pixel, and
a one-pixel line falls between the samples and vanishes. (You cannot average
class ids either: the mean of class 0 and class 2 is not class 1.) `shrink_mask`
instead makes one 0/1 image per class, *area-averages* each, and gets the share of
every target pixel covered by each class. A pixel is lane from 35% paint
(`LANE_VOTE`), and the raw share is saved too: the lane head trains on that soft
target, so a thin line becomes a faint line and not a missing one.
`test_shrinking_keeps_a_one_pixel_line` guards this.

**What the labels do not contain.** Transverse stop lines and crosswalks are
labelled *road*, not lane marking. So this model does not detect stop lines, and
that is correct behaviour.

**Augmentation** (`random_window`, `jitter_colours`). We cannot add drives, but we
can stop the network from relying on what will change on another camera:

| change | imitates |
|---|---|
| zoom 1-1.8x, random crop | other lenses and mounting positions |
| 4:3-like and 16:9 crop shapes | cameras of other formats |
| horizontal flip | traffic on the other side |
| gamma, contrast, brightness, tint, saturation, grey | weather, exposure, sensors, clean game textures |
| shadow, blur, noise | trees and buildings, dirty glass, night sensors |

Geometry must change the image and both labels identically; colours change the
image only. Dark frames are never darkened further (nothing would be left to see).

## 6. The losses

Lane paint is **0.7% of all pixels**. A network that always answers "no paint" is
99.3% accurate and useless. This *class imbalance* shapes everything here.

**Cross-entropy** for the five classes. The network outputs scores `s_c`;
`softmax` gives `p_c = exp(s_c) / sum exp(s)`, and the loss is `-w_t log p_t` for
the true class `t`. The weights `w` (lane 2.5, movable 2, undrivable 0.8) keep small
classes from being ignored.

**Weighted binary cross-entropy** for the lane head, with soft target `t` in 0..1:

    BCE = -( 3 * t * log(p) + (1 - t) * log(1 - p) )

Each pixel is judged alone. Smooth gradients, but 99% of the terms are background.

**Dice** looks at overlap: `1 - 2*sum(p*t) / (sum(p) + sum(t))`. Background that is
correctly near zero contributes nothing, so imbalance matters far less.

**Training minutes, not epochs.** On a shared CPU nobody knows how many steps fit
into 80 minutes. The learning rate is a function of *progress*, the larger of
"share of steps done" and "share of time used" (`learning_rate_factor`): 5% linear
warm-up, then a cosine down to 1%. Much of the final quality comes from the
low-rate end, so a run must not be cut off before it.

**Weight averaging** (`update_average`): we ship an exponential moving average,
`avg = d*avg + (1-d)*weights` with d up to 0.998. Single steps jitter around a good
solution; the average sits closer to its middle.

## 7. The metrics

**IoU** (intersection over union) of a class: `TP / (TP + FP + FN)`. It ignores true
negatives, so it cannot be cheated by predicting background. Mean IoU averages the
five classes. Counts are summed over all frames before dividing.

**Why lane IoU looks poor even when lanes look right.** Take a line 2 px wide and a
prediction shifted by 2 px: no overlap, IoU 0. For steering that shift is
irrelevant. So we add a **tolerance F1**:

- precision: share of predicted paint pixels with true paint within 3 px (at 640 px width);
- recall: share of true paint pixels with predicted paint within 3 px;
- `F1 = 2PR/(P+R)`.

"Within 3 px" is computed by *dilating* one mask with a disc of radius 3 and
intersecting it with the other. `test_scorer_tolerates_a_two_pixel_shift...` shows
the same 2 px shift scoring F1 = 1 and IoU = 0.

Read them together. A tolerance score alone would hide lines drawn too thick.

## 8. Inference details (`SegmentationModel.predict`)

1. Shrink to about 512 px wide, both sides multiples of 32 (`network_size`), keeping
   the aspect ratio: 640x480 -> 512x384, 1280x720 -> 512x288. Area averaging again.
2. Run the network. Every batch norm has been folded into its convolution
   (`fuse_batch_norms`). At inference BN is `a*x + c` with constants, and
   `a*(w*x + b) + c = (a*w)*x + (a*b + c)`: just another convolution.
3. Upsample class *scores*, then take the argmax, then enlarge ids by "nearest".
   The order matters: scores can be interpolated, class ids cannot.
4. The network contains the ImageNet mean and std itself, so training and inference
   cannot normalise differently. That mismatch is a classic silent bug.

## 9. Results and how they grew

| stage | total steps | mean IoU | lane IoU | lane F1 (3 px) | scored on |
|---|---|---|---|---|---|
| first run | 210 | 0.735 | 0.426 | 0.805 | 500 frames |
| final | 3217 | **0.802** | **0.648** | **0.912** | 500 frames |

(3217 steps = 210 + 1278 + 1729 in three runs, 89 minutes; the main run was
interrupted and finished later. See `reports/segmentation.md`.)

What to read from it:

- Large shapes are learned in minutes; thin ones take the rest. Lane precision rose from
  0.74 to 0.93, while recall moved little (0.88 to 0.89). Training mostly taught the
  lane head what is *not* paint. On the Udacity highway images the 99-step model painted
  speckles on dry hillsides; at step 420 of the main run they were gone.
- The five-class head scores 0.469 on lane markings, the lane head 0.648. The finer
  resolution and the special loss pay off.
- Night (0.918 F1) is no worse than day (0.910): headlights make paint shine and hide
  everything else. Night vehicles are harder (movable IoU 0.63 against 0.77).
- Averages hide failures: the median frame has F1 0.947, but 10% of frames are under 0.7.
  The controller must therefore survive bad frames (lane memory, confidence).

## 10. Problems we hit, and how we found them

1. **Two threads were 15 times slower than one.** An evaluation that took 2 minutes with
   one thread was unfinished after 10 with two. Measured on the loaded machine: 140 ms per
   frame with 1 thread, 2088 ms with 2, and *CPU* time rose too, from 71 to 1031 ms. A
   parallel loop ends only when its slowest thread is done; when other programs occupy the
   cores, one thread is paused while the other burns time spinning at the barrier, and this
   repeats in every layer. Rule: threads <= *free* cores. Comparing wall time with CPU time
   is what exposes it.
2. **Dice loss stayed near 0.85 while the F1 was already 0.8.** It looked like a bug. Printing
   the sums on 16 validation frames explained it: only 0.66% of pixels are paint, the mean
   predicted probability on background was 0.057, and so the background held 8.5 times
   the probability mass of all true paint. Thresholding at 0.5 hides this, soft Dice
   does not. The loss was right and kept pushing: it ended near 0.25-0.28, and the best
   threshold moved from 0.7 back to about 0.5.
3. **One batch norm survived fusing.** The first `fuse_batch_norms` looked for a convolution and
   a batch norm next to each other *in one module*. In ResNet-D the first layer is a
   `Sequential` of three convolutions, whose batch norm lives outside it. A test asserting
   "no BatchNorm2d left and output unchanged" caught it. The fix walks all layers in definition order.
4. **`Cannot cast ufunc 'add' output from float64 to int64`** in the scorer. Summing a uint8 array
   gives uint64; numpy mixes uint64 and int64 into float64. `cv2.countNonZero` returns plain ints.
5. **146 leaking validation frames** in the upstream split (section 5). Found by counting drives, not by
   looking at scores: leakage never causes an error, only flattering numbers.
6. **A stopped run.** The machine was paused during the main run. The averaged weights saved every five
   minutes meant only a few minutes were lost, and `--init` continued from them. Note that `--init`
   restores weights only, not optimizer state, hence the new warm-up.

## 11. Tuning knobs

| knob | effect |
|---|---|
| `input_width` (512) | 640 gives lane F1 0.916 instead of 0.912, for 56% more pixels |
| lane threshold (0.5) | F1 hardly changes from 0.3 to 0.7; lower for recall, higher for precision |
| `LANE_POSITIVE_WEIGHT` (3) | higher: more, thicker paint; lower: cleaner but with gaps |
| `LANE_LOSS_WEIGHT` (2) | balance between lanes and classes |
| `CLASS_WEIGHTS` | raise `movable` if vehicles are missed |
| `--minutes`, `--epochs` | the scores were still rising slowly when we stopped |
| `--train-early-layers`, `--crops` | with a GPU: unfreeze, and use 384x640 crops |
| `LANE_VOTE` (0.35) | how much paint makes a stored pixel "lane"; needs a new download |

Only the first two rows were measured. The others are what the design predicts.

## 12. Questions and answers

**Why segment lanes instead of using Canny edges and a Hough transform?**
Edges come from shadows, kerbs and tar seams as well as from paint, and thresholds tuned for one road fail
on the next. The network learned from 5000 varied frames what paint looks like in context. The classical
method is still useful to know, and needs no training data.

**Your lane IoU is only 0.65. Is that bad?**
For lines 1-3 px wide, a one-pixel border error costs a large part of the IoU. With a 3 px tolerance, precision is
0.93 and recall 0.89. Steering fits a curve through hundreds of these pixels, so small border errors average out.

**Why not report pixel accuracy?**
It is 96%, but a model that never predicts paint would lose under one point of it. Use metrics that ignore true negatives.

**Why combine BCE and Dice?**
BCE gives every pixel a smooth, well-behaved gradient but is swamped by background. Dice measures overlap and resists
imbalance, but its gradient is noisy when there is little paint. Together they cover each other's weakness.

**What is a skip connection in the decoder for?**
Coarse features know what is there, fine ones know where. Without skips, thin lines cannot be placed accurately.

**How do you know there is no leakage?**
The split is by drive, a test checks that no drive is shared, and we counted 0 on the real files. The remaining overlap is
the *cars*: 14 validation frames come from cars absent from training, and lane F1 there is 0.79. That is too few frames for a firm
conclusion, but it warns that a new camera may do worse.

**Why freeze the first layers?**
They detect edges and colours, which ImageNet teaches well, and they are expensive since they run at high resolution.
Freezing saved 27% of the step cost, so more images fit into the same time. We did not run the comparison without freezing.

**Why average the weights?**
SGD-type steps are noisy. The average of recent weights is less noisy and usually generalises better, at the
price of one extra copy of the model.

**Is it legitimate to test this in a game if it never saw one?**
It is the honest version of the test: the game is a new domain, like another country. Colour and blur augmentation makes the
transfer more likely; training on game frames would hide whether the model learned roads or our renderer.

**What would you do next with a GPU?**
All 8,742 usable training frames, larger crops, all layers trained, 40 epochs; then look at the worst frames again, and add data
for what fails: worn paint, shade, pale concrete.
