# Notes: from network outputs to a scene in metres

Raw material for the guide. Code: `perception/{geometry,lane_fit,lanes,tracker,
free_space,depth,pipeline,visualize,config}.py`, `scripts/run_video.py`,
`scripts/evaluate_lanes.py`. Numbers: `reports/pipeline.md`.

## 1. The camera: why one image is enough for metres

A pixel is a *direction*, not a place. Turning it into a place needs one more
fact, and driving has a good one: tyres, feet and paint are on the road, and the
road is (nearly) a plane a known height `h` below the camera.

Frames. Image: `u` right, `v` down. Vehicle: `x` forward, `y` **left**, origin on
the ground below the camera. `y` left makes "positive = left" true for offsets,
headings, curvature and steering at once; most sign bugs come from mixing this up.

Normalise the pixel by the intrinsics (focal length `fx, fy` in pixels, centre
`cx, cy`): `a = (u-cx)/fx`, `b = (v-cy)/fy`. For a camera pitched down by `p` the
ray in vehicle axes is

    ray = (cos p - b sin p,  -a,  -(sin p + b cos p))

It meets the ground after scale `t = h / (sin p + b cos p)`, so
`x = t (cos p - b sin p)`, `y = -a t` (`CameraModel.pixel_to_ground`). With
`p = 0` this is the formula worth remembering:

    x = fy * h / (v - v_horizon)

Hand check (in the tests): f = 500, h = 1.2, 60 px below the horizon -> 10 m.

**Horizon.** The denominator is zero at `b = -tan p`: row `cy - fy tan p`. Rays
above it never meet the road, so the function returns nan there, not a huge number.

**Error grows with distance squared.** `dx/dv = x^2 / (fy h)`. In the game camera
(fy h = 613) one pixel is 0.16 m at 10 m, 1.5 m at 30 m and 5.9 m at 60 m.
`CameraModel.distance_sigma` hands exactly this to the tracker.

**Pitch error** `d` radians: the reported distance is `h/(b+p)` instead of
`h/(b+p+d)`, an error of about `x^2 d / h`. Half a degree at 20 m is 2.9 m.
Pitch is the number to get right.

**Bird's-eye view.** Mapping a plane to an image is a homography (3x3, 8 free
numbers), so 4 point pairs define it. `BirdsEyeView.warp` computes 4 ground points
with the camera model and lets OpenCV do the rest. The lane code does *not* warp
images: it projects the few hundred pixels that matter, which is faster and does
not blur far lines into fat blobs. The warp is there for teaching and debugging.

### Distance to objects (`object_distance`)
1. Middle of the box's bottom edge -> ground. No assumption about object size.
2. Bottom edge near the horizon -> similar triangles: `depth = fy * H / box_height`.
3. Box cut off by the image border: the real contact point is lower, hence nearer.
   Both methods then overestimate, so take the smaller.
4. Signs and lights hang on poles: only method 2, with known sizes
   (`DEFAULT_HEIGHTS_M` in `pipeline.py`).

**Calibration of known object sizes.** In method 2 the distance is proportional to the
assumed height, so a wrong size is a wrong distance by the same factor. "Traffic light" is not one
size: a bare housing is about 0.95 m, the game's light has a 1.4 m backboard and the detector boxes
all of it. With 0.95 m every range came out at 0.68 of the truth and the car stopped 7 m short.
`object_heights` in a camera file overrides the defaults for the place that camera drives in;
misspelt keys raise an error. This is calibration, like the focal length: fixed beforehand, never
read from the game while driving.

### Calibrating footage nobody calibrated (`configs/cameras/udacity.yaml`)
* Intrinsics: `cv2.calibrateCamera` on the repository's chessboard photos.
* Pitch: parallel lines on the road meet at the vanishing point, which lies on the
  horizon. Left and right lane lines in 182 frames meet at row 420.5, so
  `p = atan((388.6 - 420.5)/1150.6) = -1.6 deg` (`vanishing_point`,
  `pitch_from_vanishing_row`).
* Yaw: the vanishing column is 645 rather than 672. For small angles turning the
  camera equals shifting `cx`, so `cx = 645`.
* Height: on a flat road the lines spread by `W/h` pixels per row. Measured 3.05
  with W = 3.7 m (US freeway) gives h = 1.22 m.

## 2. The ego lane (`lane_fit.py`, `lanes.py`)

Input: the lane-probability map. Output: `y(x) = c0 + c1 x + c2 x^2`, the lane
centre in metres. c0 = where the centre is, c1 = heading (slope), 2 c2 = curvature.

**Step 1, points (`extract_lane_points`).** Perspective gives the nearest 5 m half
of all pixels. Rows are therefore chosen 25 cm apart *on the road*, and each point
carries a weight in metres of road. Each row is cut into runs of paint, and each run
becomes its probability-weighted centre, finer than a pixel. Two filters cost one
line each because everything is in metres: a run wider than 0.6 m is not a lane line
(stop lines vanish), and four or more bars closer than 1.7 m are a zebra crossing.

**Step 2, vote (`vote_shape`).** All lines on a road share one shape. Try 21
headings x 41 curvatures = 861 shapes; for each, take every point's sideways distance
to the shape and histogram the distances. The right shape makes all lines pile up
into needles, a wrong one smears them. Score = sum of squared bins (100 points in one
bin score 10000, spread over ten bins 1000). This is a Hough transform for parallel
curves, vectorised with one `np.bincount`.

*Why not the classic sliding window?* It starts from a histogram of the bottom of the
bird's-eye image and climbs. If the bottom shows a gap between dashes it starts in the
wrong place, and each line is followed alone. Voting uses all paint at once.

**Step 3, pair (`find_lines`, `choose_ego_pair`).** Peaks are lines with a position
and a support in metres of paint. Every pair 2.5-4.8 m apart and every single line
(+ half the known width) is a candidate lane; score = evidence - odd width - distance
from where the lane was. Single lines compete with pairs under the same score.

**Step 4, fit (`fit_lane`).** Not two separate polynomials but one system for
centreline and width. A point on side s = +1 (left) or -1 (right) satisfies

    cos(theta) (y - c0 - c1 x - c2 x^2) = s (w + g x) / 2

* `cos(theta)` turns the vertical gap into the perpendicular distance.
* Shared c1, c2: a solid line lends its shape to a dashed partner.
* Priors are extra rows: `w = 3.6 +- sigma`, `c2 = last c2 +- 0.003`. With one line
  visible, the width row alone decides w. "Offset by half a lane width" needs no
  special case.
* Cauchy weights `1/(1+(r/sigma)^2)`, re-solved 8 times, with a shrinking gate.
* `g`, lane growth per metre, should be 0. It soaks up the car's nodding.

*Model error.* A circle is not a parabola: the next Taylor term is `k^3 x^4 / 8`.
`_model_error` adds what is left after fitting to each point's sigma, so in a tight
bend the fit is good near the car instead of mediocre everywhere, and `x_max_m`
shrinks (R = 15 m: about 15 m).

**Step 5, time (`LearnedLaneEstimator._track`).** Exponential smoothing written with
real time, `blend = 1 - exp(-dt/tau)`, tau = 0.1 s, so 10 Hz and 25 Hz behave alike.
A jump over 0.8 m must repeat on 3 frames before it is believed, unless it is about one
lane width: that is a lane change. When nothing is seen the last lane is returned
as `source="memory"` with confidence times `exp(-age/0.7 s)`, for 1.2 s at most.

**Fallback (`_from_road`).** No paint: take the kerb on our side from the road mask and
keep half a lane from it; on a road about one lane wide use its middle. Confidence is capped
at 0.4 so the controller slows down.

**Auto-pitch (`PitchTracker`).** A wrong pitch makes parallel lines open or close with
distance: `reported y = true y (1 + d x / h)`. So `g / w * h` *is* the pitch error.
Integrating it slowly finds the mounting angle while driving. A coarse search over
+-4 deg on the first 10 frames gets it started. Checked against comma.ai's ground
truth after 12 s per drive: within 0.1 deg on four drives, 0.6 deg off on the fifth, a
suburban road with little paint.

**Baseline (`ClassicalLaneDetector`).** Grey, blur, Canny, region of interest, Hough
segments, split by slope, average. The region is derived from the camera (a 6.4 m wide,
25 m long strip) rather than hand-drawn. It is right on a sunny motorway and gives up
when paint is faint or the road bends. Seeing why it fails is the point.

## 3. Tracking (`tracker.py`)

Detections have no memory. SORT: predict, match, update.

* **Kalman filter** (`ConstantVelocityFilter`). State = position and velocity; P is
  their covariance. Predict: `p += v dt`, `P = F P F' + Q`. Update: gain
  `K = P[:,0]/(P[0,0]+R)`, then move both p and v by `K * innovation`. Velocity is never
  measured, but P's off-diagonal term knows that "further than predicted" goes with
  "faster than believed". All box coordinates share one 2x2 P because their noise is the same.
* **Hungarian algorithm** (`scipy.linear_sum_assignment`) finds the pairing with the
  largest *total* overlap. Greedy matching can take a neighbour's best partner.
* **Buffered IoU:** boxes grow 15 % before the overlap test, otherwise a small, quick
  pedestrian does not overlap himself one frame later.
* **Class consistency:** car/truck may swap by vote, car/person may not match.
* **Distance and speed** get their own filter in metres. Its measurement noise is
  `distance_sigma(x)`, so far measurements move it little. `rel_speed_mps` stays None
  until its own sigma is below 2.5 m/s: "unknown" is better than a wild number.
* An innovation is clipped at 3 sigma: a box cut in half by a passing car must not throw
  the car ahead 20 m forward.
* `min_hits = 2` hides one-frame ghosts; `max_age = 10` bridges occlusions.

**Signs and lights (`LabelVoter`)** ask "what does it say", so labels vote: each reading
adds its confidence, all scores decay by 0.6. One misread frame loses; a light that
truly changes wins after 2-3 readings. "Unknown" counts for a tenth. A sign we pass at speed moves
several widths between looks; it is followed that far only if the label is the same, it does not
shrink and it moves away from the vanishing point. Between looks the last result is repeated, and
`seen_at_s` tells the controller that it is a repeat, not a second sighting.

## 4. Free space, depth, pipeline

* `estimate_free_space`: per column, scan up from the bonnet to the first non-road
  pixel. What is behind an obstacle is not free. `distance_ahead_m` walks a 2 m wide strip
  along the lane.
* `remove_bonnet`: in the training photos the bottom rows are nearly always our own bonnet, so
  the network answers "ego car" there even for a camera that sees none. With
  `bonnet_visible: false` in the camera file each such pixel takes the label of the first other pixel
  above it. Not simply "road": a pedestrian right in front of the car must not be painted over.
* `DepthEstimator` (MiDaS) is off: its output is relative inverse depth with unknown scale
  and shift per frame. Pretty, not usable for braking.
* `PerceptionPipeline`: networks are injected or loaded lazily, so tests run with fakes
  in seconds. Slow stages run every Nth frame; tracks coast in between. A lane from a mask
  that was not refreshed is labelled "memory", never "lanes".
* CPU threads (`choose_cpu_threads`): a network's threads meet after every layer. If another
  program holds one core, all of them wait for the slowest; two threads measured 15x slower than one
  on a busy 2-core machine. Default: idle cores only, at most 4. ultralytics resets the number on its
  first call, so the pipeline sets it on every frame.

## 5. Bugs actually hit

1. **Classical detector found nothing on perfect images.** The textbook trapezoid (from
   42 % to 58 % of the width at 60 % height) belongs to another camera; in ours the lane lines
   ran outside it. Fix: compute the region from the camera model.
2. **Auto-pitch never moved.** The first version fitted a slope to the residuals. But with 2 deg
   error the lines fan out beyond the outlier gate, so the evidence had already been thrown
   away. Fix: make the growth `g` an unknown of the fit itself.
3. **At 3.5 deg it still found nothing:** too far off for any pair to look like a lane. Fix: the
   coarse search. A local method needs a global start.
4. **Zebra filter missed wide bars:** it ran after the width limit had already removed them, so
   fewer than four were left. Order of filters matters.
5. **A lone dash bent the lane** at a junction: with little paint, heading and curvature
   were free to chase noise. Fix: `ShapePrior` around the last lane.
6. **`enable_signs=False` still ran the sign network** when one was injected. A test with
   call-counting fakes caught it.
7. **c0 in tight bends is not the offset at the car.** The camera sees nothing nearer than
   3-4 m; c0 there is an extrapolation. Steer with `y_at(lookahead)`.

## 6. Knobs

| Symptom | Knob |
|---|---|
| Lane jitters | `LaneConfig.smoothing_tau_s` up (costs lag) |
| Lane reacts late in bends | the same, down |
| Gives up in long gaps | `memory_s` up |
| Shadows taken for paint | `lane_prob_threshold` up |
| Wrong distances everywhere | camera YAML: pitch first, then height |
| Unknown mounting angle | `PerceptionConfig.auto_pitch = True` |
| Ghost tracks | `track_min_hits` up |
| Ids change after occlusion | `track_max_age` up |
| Lights or signs at the wrong range | `object_heights` in the camera YAML |
| Slow on a busy CPU | `cpu_threads = 1` (`--threads 1`) |
| Too slow | `signs_every`, `segment_every`, `detect_every` up |

## 7. Questions and answers

1. **How can one camera measure distance?** By adding a fact: the contact point is on a plane of
   known height. `x = f h / (v - horizon)`. No plane (signs) -> known size.
2. **How does the error behave?** Quadratically with distance; one pixel is 0.16 m at 10 m but 5.9 m
   at 60 m.
3. **What breaks the flat-road assumption?** Hills, speed bumps, braking (nodding). They act like a
   pitch error, which is why the fit has a growth term.
4. **Why fit both lines jointly?** Half the unknowns, and the good line helps the bad one.
5. **Why Cauchy weights and not RANSAC?** RANSAC is good at finding a start among gross outliers; the
   vote does that here. From a good start, reweighting uses all inliers and gives the same answer
   every time.
6. **Why is a prior "just another row"?** Least squares minimises squared (residual/sigma). A belief
   "w = 3.6 +- 0.3" is the residual (w - 3.6)/0.3.
7. **Where does the tracker get velocity from?** From the position-velocity covariance.
8. **Why Hungarian and not nearest neighbour?** It optimises the sum over all pairs.
9. **Why must smoothing use dt?** A fixed blend of 0.3 per frame is a different filter at 10 and 25 fps.
10. **Why say "memory" instead of just returning the last lane?** The controller must be able to tell
    seeing from remembering, and slow down.
