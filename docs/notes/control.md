# Notes: decision and control

Raw material for the project guide. Code: `control/`, `scripts/drive.py`,
`scripts/evaluate_driving.py`. Tests: `tests/test_control*.py`.

## 1. The problem

Perception hands over a `ScenePerception` (lane as a parabola in metres, tracked
objects, signs, lights) and the car a speedometer reading. Control must return
`steer`, `throttle` and `brake`, many times per second, although

* distances are wrong by 10-20 %, mostly in the same direction for a while,
* detections flicker, change identity, and are sometimes plain wrong,
* the picture is 0.1-0.3 s old when the answer arrives,
* things disappear exactly when they matter: a stop sign leaves the picture
  about 4 m before the camera reaches it (it stands ~2.75 m to the right and half the field of view is
  32.5 deg: 2.75 / tan 32.5 deg = 4.3 m).

One step (`DrivingController.step`):

    odometry -> undo image age -> lane memory -> obstacles, signs, lights
             -> behaviour (acceleration + mode) -> pedals
             -> steering

## 2. Frames and the bicycle model

Vehicle frame: origin on the ground under the camera, x forward, y left. Angles
are counter-clockwise, so positive always means left.

The kinematic bicycle model merges the two wheels of each axle. If nothing slips,
each wheel moves along its own direction, both axles circle around one point, and

    curvature kappa = tan(delta) / L        (L = 2.7 m wheelbase)
    d psi / dt      = v * kappa

The *rear axle* is the point that moves exactly along the car's heading. The
camera is 1.5 m ahead of it and swings sideways in a turn. Forgetting that lever
arm makes the car think it is 1.5 m further along the curve than it is.

## 3. Odometry: the trick everything else uses

`control/odometry.py` integrates speed and *commanded* curvature. This is dead
reckoning: it drifts, so it is only trusted for a second or two, or for distance
along the road (where the speedometer is good). It solves three problems:

1. **Latency.** An image from 0.3 s ago at 12 m/s was taken 3.6 m back.
   `Odometry.since(t_image)` gives the motion since then, and `shift_lane` moves
   the measured lane into the present.
2. **Dropouts.** The lane is painted on the road, so when it is not detected it
   still moves in a way we can calculate.
3. **Things out of sight.** A stop sign becomes a number on the odometer. Its
   distance is known for ever after.

### Moving a parabola

With `y(x) = c0 + c1 x + c2 x^2` and a car motion `(dx, dy, dpsi)`:

    c0' = c0 + c1 dx + c2 dx^2 - dy
    c1' = c1 + 2 c2 dx - dpsi
    c2' = c2

(substitute x -> x + dx, subtract our own sideways motion and rotation; small
angles). `test_shift_lane_matches_exact_geometry` compares it with an exact rigid
transformation: within 3 cm at 10 m.

## 4. Lane memory (`control/lane_memory.py`)

A predict/correct filter. *Predict* with odometry, *correct* by blending in the
measurement with a gain that depends on time step and confidence. Because the
prediction already contains our own motion, smoothing causes much less lag than
an ordinary running average, which would drag the old lane along with the car.

Safeguards: a lane that jumps by more than 0.9 m at 8 m ahead is ignored unless
it persists for 0.5 s (typical cause: the detector locks on to the neighbouring
line); implausible widths and low confidence are ignored; perception's own
"memory" lanes are not counted as measurements.

When blind: 0.8 s at full speed on memory, then slowing in proportion, and a stop
after 3 s or 22 m. If the lane comes back, driving resumes. The steering keeps
following the *remembered lane*, not a frozen wheel angle, so a dropout in the
middle of a bend is driven through.

## 5. Steering (`control/lateral.py`)

### Pure pursuit (default)

Pick the point on the lane centre at distance `Ld` from the rear axle and drive
the arc that passes through it. An arc tangent to the heading through a point at
distance Ld and sideways offset y has curvature

    kappa = 2 y / Ld^2

Derivation: the circle's centre is (0, R). The point satisfies
x^2 + (y - R)^2 = R^2, so x^2 + y^2 = 2 R y, and x^2 + y^2 = Ld^2.

`Ld = 4 + 0.6 v`. Gain is 2/Ld^2, so a short lookahead is precise but nervous, a
long one smooth but slow. Growing with speed keeps the *time* to the goal point
similar, which is what stability depends on.

### Feed-forward and feedback

On a perfect arc, pure pursuit returns exactly the lane's curvature (tested). So
its output can be split into feed-forward (the lane's own curvature, smoothed over
0.3 s) and the rest, which is a response to error:

    kappa = kappa_lane + 0.85 * (kappa_pursuit - kappa_lane)

Scaling only the error part calms the steering without cutting corners. Scaling
the complete expression would under-steer in every bend.

### Stanley (alternative, `lateral_method="stanley"`)

    delta = heading_error + atan(k * offset / (v_soft + v))     at the front axle

Offset decays exponentially with rate k, and there is nothing to tune with speed.
In our toy world it is as good as pure pursuit on straights (RMS 2-3 cm) but bad
in the sequence of tight bends (RMS 0.8-1.8 m against 0.09-0.11 m). It needs the
lane *at the front axle*, 1.2 m ahead of the camera, where nothing is seen; the
parabola is fitted from 3 to 30 m and extrapolating it backwards at the entry of a
25 m bend is poor. Pure pursuit reads it where it was measured. Caveat: the toy's
fit weights all points alike; a fit that favours near points would be kinder.

### Limits

Rate limit 0.6 rad/s (the game's wheels are no faster), a short low-pass, and
`v^2 * kappa <= 4 m/s^2`: at speed, even a completely wrong lane cannot cause a
violent swerve.

## 6. Speed (`control/longitudinal.py`)

Every rule answers one question: *which acceleration would you allow?* The
smallest answer wins.

* **PI controller** for the target speed. P reacts, I learns the steady push that
  drag needs. No D: it would amplify noise and the plant is already well damped.
  *Anti-windup*: integrate only while the PI output is really applied and not
  saturated. Otherwise a 9 s red light fills the integral and the car leaps at green.
* **Stopping**: follow v(d) = sqrt(2 a d). Its slope is infinite at d = 0, which
  jerks, so the last `a` metres use v = d / 1 s. The two curves are shifted to
  meet with equal speed *and* deceleration.
* **IDM** for following: a = a_max (1 - (v/v0)^4 - (s*/s)^2) with
  s* = s0 + vT + v dv / (2 sqrt(a_max b)). Our PI does the free-road part, so v0
  is infinite here.
* **Speed caps**: limit signs; curve speed sqrt(a_lat / kappa); sight (must be
  able to stop within the lane we see: sqrt(2 a x_max)); lane confidence;
  pedestrians at the kerb.
* **Pedals**: throttle = a/3 or brake = -a/8, never both. Jerk is limited except
  in an emergency.

Curvature is proportional to 1/R, cornering force to v^2 kappa. Halving the speed
quarters the force: that is why "slow in" works.

## 7. Behaviour (`control/behavior.py`, `control/road_rules.py`)

Modes: cruise, follow, stopping, stopped, lost, emergency. Rules are independent
and each proposes an acceleration; the minimum names the mode. Advantages over one
large if-else: a new rule can only make the car more careful, and combinations
(a red light *and* a car in front) need no code. One exception: an emergency
overrides instead of competing (see bugs).

**Stop sign**: CLEAR -> APPROACHING (3 sightings) -> WAITING (2 s) -> CLEAR.
Position filtered in odometer coordinates; the variance has a floor because range
errors are correlated. The networks do not report the painted stop line, so it is
inferred: in the game the sign stands 2.5 m beyond the line and the light 4.5 m
(`stop_sign_beyond_line_m`, `light_beyond_line_m`), and we aim to stop the bumper
1 m before the line (`line_margin_m`). These are facts about this game, not about
the world; a real car would detect the line or use a map. After obeying, sightings within 15 m of that position are
ignored, so the same sign is not obeyed twice.

**Traffic light**: colours collect evidence (sum of confidences, fading with
0.8 s), so one misread frame changes nothing. A decided colour is *kept* when the
light leaves the picture. Dilemma zone: stop only if v^2/(2d) <= 6 m/s^2 for red,
3 for yellow. Once stopping, only green releases us, or 12 s of standing in front
of a light that is no longer visible, after which we creep at 2 m/s. That last
rule is a compromise: a false detection would otherwise block the car for ever.

**Speed limits**: frames vote, weighted by legibility, the winner needs 1.5 times the runner-up's votes, and
it is applied at the sign. For a lower limit we start slowing before it.

**Obstacles** (`control/obstacles.py`): one Kalman filter along the road, one
across, per road user. In odometer coordinates a parked car has a constant
position, whatever we do, so the velocity state is the object's true speed.
*Corridor*: sideways position is measured from the curved lane centre, not from
straight ahead. Entering and leaving have different thresholds (hysteresis).
Doubt counts in opposite directions: a vehicle must be clearly in our lane before
we brake, a pedestrian must be clearly out of it before we do not.

**Pedestrians**: yield if in the corridor, or if walking towards it and arriving
before we are past (plus 1 s). Near the kerb we drive at most 8 m/s.

**Emergency**: required deceleration v^2 / (2 (gap - 1 m)) >= 4.5 m/s^2 or time to
collision < 1.2 s. Released only below 1.5 m/s^2. An oncoming vehicle must have
been in our lane for 0.5 s before it can trigger this (see bugs).

## 8. Testing without a game (`control/toy_world.py`)

About 300 lines simulate a road, a bicycle-model car, traffic and an imperfect
perception: slowly wandering range bias (10 %), white noise (8 %), dropouts, id
switches, latency. A 60 s drive takes about 0.25 s of CPU. All tuning started
here. Its weakness: it only contains the errors we thought of. That is what the
closed loop in the game is for.

## 9. Honesty by construction (`control/closed_loop.py`)

The game sends ground truth with every frame. `drive_episode` passes on only
`Sensors(frame_bgr, ego)`, a type without a field for it. The test
`test_vision_drive_never_reads_ground_truth` replaces ground truth by an object
that raises on any access, and another checks that commands are identical when it
changes. `--perception oracle` deliberately breaks the rule through `OracleSim`,
to answer "is it the eyes or the hands?", and is labelled as such in the report.

`scripts/evaluate_driving.py` scores route completion, lateral error, lane
departures, collisions, stop signs and red lights run, speeding, jerk. Results are
keyed by scenario, seed, settings and a fingerprint of the weight files, so a long
batch can be resumed and results of different models never mix. The seed changes
only the *look* (trees, houses, sky, asphalt). Traffic is the same every time.
Two seeds therefore test robustness of perception, not of decisions.

## 10. Bugs we really had

1. **Comfort limit during an emergency.** In the toy world a pedestrian stepping
   out was still hit in 6 of 30 runs although the log showed -8 m/s^2 requested.
   The trace showed the braking ramping up over 0.7 s. Cause: the pedestrian rule
   and the emergency rule both asked for -8, `min` returned the first one, so the
   mode was "stopping", and only "emergency" skips the jerk limit. Now an
   emergency overrides the vote. 2 of 30 remained in that scenario, in which the
   pedestrian starts to cross 25 m in front of a car doing about 10 m/s.
2. **People at the kerb seemed to sway.** lateral = range x bearing, so range noise
   leaks into the sideways position, and standing pedestrians "walked" towards the
   road. A camera measures bearing well and range badly, so we now multiply the
   bearing by the *filtered* range. That, and a doubt that grows with d^2 (an error
   in the lane's curvature shifts its centre by dc2 d^2), removed most false yields.
   Being too doubtful, however, delayed the reaction to real crossings. The way out
   of that trade-off was not a filter constant but behaviour: slow down near people.
3. **Phantom emergency brake in "curves"** (first vision run, t = 35.4 s: full
   brake from 45 km/h for a car in the opposite lane). Replaying the CSV log
   through the controller reproduced it without the game. Measured offsets from our
   lane were 6.0, 6.4, 4.8, 3.8, 3.1 and 1.6 m while the true one was 3.5 m: far
   away the range was too long, so in the bend the car seemed to be outside, then
   "drifted" in, and the last box lagged behind a car passing at 25 m/s. Our filter
   extrapolated the drift. Fixes: vehicles are assumed to keep their lane (small
   prior for sideways speed), and an oncoming one must stay in our lane for 0.5 s.
   The first fix alone was not enough: the regression test built from the log
   still failed. Always check that a regression test fails without the fix.
4. **Half a car is not a narrow car.** When a passing car is cut off by the
   picture's edge, the middle of the visible part is too far inside, so it seemed to
   swerve into our lane. For cut boxes we now start from the visible edge and add
   half a typical width (`ObstacleTracker._lateral`).
5. **"Lost" that looked like "cruise".** With an outdated image the sight-distance
   cap slowed the car before the lane rule did, so the display said "cruise" while
   the car was driving blind. A unit test caught it. While blind, only the lane rule
   is in charge.
6. **Creeping at red.** Distance noise moved the estimated stop point back and
   forth, and the standing car inched forward more than ten times. Now it needs a clear wish
   for acceleration (1.5 m/s^2) to leave a standstill in front of a line.

7. **"Traffic light, colour unclear" for eight seconds.** Far lights are detected with
   a confidence of 0.25-0.5. With networks on every 3rd frame the fading evidence
   settled below the threshold of 1.0, so the colour was never accepted although
   every single reading was right. The threshold is now 0.6 and evidence fades more
   slowly. A threshold on accumulated evidence silently depends on the frame rate.
8. **Stopping 7 m short of the line.** Not a control bug. Perception turns box height
   into range assuming a light 0.95 m tall, but the game's light has a 1.4 m
   backboard, so every range is about 0.68 of the truth (13.6 m reads as 8.6 m).
   Known-size ranging is only as good as the known size. Short of the line is the
   harmless side; a light smaller than assumed would make the car overshoot.

9. **One look counted as three witnesses.** The sign networks rest on some frames and
   the pipeline repeats their last result. Each copy counted as a new sighting, at
   the old distance. `NewSightings` now uses `seen_at_s` to let each through once and
   places it where the car was at that time. With honest counting the thresholds had
   to come down, or a sign first read at 25 m is confirmed too late; and a first,
   unconfirmed sighting already eases off (`StopSignRule.suspected`). In the toy
   world, 48 km/h and first sight at 25 m: 37 of 40 stops before the line, the other
   three at most 0.2 m over it.
10. **"Not detected" was read as "not there".** Standing 5 m behind a car, the
   controller drove off one second after the detector lost it. `control/clearance.py`
   now holds the place until the obstacle is seen leaving or segmentation shows free
   road beyond it. Without either: creep at 1 m/s after 15 s, or after 45 s if the
   road still looks blocked, stop again at 1.5 m, and only move on after another
   45 s. The last step is a compromise against waiting for ever for a shadow; a
   real car should ask a human. The same module slows the car (at most 3.5 m/s^2)
   when free road ends within 15 m without a known object to explain it. That
   protects at town speed only: from 50 km/h, 15 m are too short.
11. **Two limit signs became one.** Readings of a 30 sign and a 70 sign 20 m behind
   it fed one position and one ballot. Signs clearly apart now vote separately.
12. **Honest counting uncovered a misreading.** After fix 9 the car ignored the 30
   sign in town: the classifier read "50" six times from 34 to 19 m and "30" only
   closer in. Double counting of the near readings had hidden that. Far misreadings
   are systematic, not random, so votes now fall with (15 m / d)^4.

### Development results in the game (not the final evaluation)

One run each, scenery seed 0, vision only, sign reading off, networks on every 3rd
frame (0.3 s), stock YOLO11n detector:

| run | result |
|---|---|
| town | finished; lateral RMS 0.06 m, max 0.21 m; stopped for the crossing pedestrian with an emergency brake; ran the stop sign and exceeded the 30 limit, as it must without sign reading |
| curves | finished; lateral RMS 0.05 m, max 0.17 m; one phantom emergency brake (bug 3, fixed afterwards but not re-driven) |
| red light | started 70 m before the line, timed to meet red: seen from the start, stopped about 7 m before the line, left on green |

With ground truth instead of networks ("oracle") the town run had 0.02 m RMS, no
collision, a legal stop at the sign. So about 0.04 m of the error comes from vision.

## 11. Tuning knobs worth knowing (`control/config.py`)

| Knob | Raise it | Lower it |
|---|---|---|
| `lookahead_time_s` | calmer, cuts corners | tighter, may oscillate |
| `feedback_gain` | corrects offsets faster | softer steering |
| `lane_filter_tau_s` | smoother with noisy lanes | reacts faster |
| `curve_lat_accel_mps2` | faster in bends | more comfortable |
| `idm_time_headway_s` | larger gaps | closer following |
| `obstacle_confirm_hits` | fewer phantom reactions | earlier braking |
| `corridor_margin_m` | brakes for more cars beside us | fewer false alarms |
| `emergency_decel_mps2` | later, rarer full braking | earlier |
| `light_confirm_evidence` (depends on frame rate) | fewer wrong colours | earlier reaction |
| `line_margin_m` | stops earlier | risks crossing the line |

Method: change one, run `pytest tests/test_control_toy_world.py`, then a game run.

## 12. Limits

* One lane only: no lane changes, no overtaking, no turning at junctions.
* The parabola describes about 40 m of gentle bend, not a tight corner.
* No right of way: at the stop sign we wait 2 s but do not check cross traffic.
* Unknown obstacles (anything the detector has no class for) are not seen.
* The speed limit before the first sign is a guess of 50 km/h. On the "highway"
  scenario the first sign stands at the start, outside the view, so the car
  drives 50 where 80 is allowed.
* A red light that is first seen too late to stop for is driven through on purpose.

## 13. Questions and answers

**Why take the minimum of accelerations instead of a big state machine?**
Rules stay independent, and adding one can only make the car more careful. State
machines remain where memory is needed: stop signs, lights.

**Why is the lookahead measured from the rear axle?** Only the rear axle moves
exactly along the car's heading, which the formula 2y/Ld^2 assumes.

**What happens if the lookahead is too short or too long?** Gain is 2/Ld^2. Too
short: high gain plus delay gives oscillation. Too long: the arc cuts bends.

**How do you deal with 300 ms of latency?** Every scene carries the time of its
image. Odometry tells how the car moved since; the lane is shifted, objects are
stored in road coordinates. In the toy world the lane error on the bend course is
0.09-0.11 m for 0, 100 and 300 ms alike.

**Why no D term?** The derivative of a noisy speed is mostly noise, and drag plus P
already damp the loop.

**What is integral windup?** The integral keeps growing while the actuator is
saturated or another rule is in charge, and must later be "unlearned" by
overshooting. We integrate only when the PI output is applied and unsaturated.

**How do you stop at a sign you can no longer see?** Its position is stored on the
odometer. The remaining distance is that position minus the current reading.

**Why different treatment of doubt for cars and pedestrians?** Costs differ. A
phantom brake for a car in the next lane is a rear-end risk many times a day; a
missed pedestrian is fatal.

**Time to collision or required deceleration?** TTC ignores what brakes can do: 2 s
is harmless at 5 m/s and critical at 30 m/s. Required deceleration v^2/(2d) scales
correctly. TTC is kept for very short distances, where v^2/(2d) at low speed looks
harmless.

**How do you know the controller does not cheat?** The loop hands over a type that
cannot carry ground truth, and a test replaces ground truth with an object that
raises on access.

**Does it generalise to a real car?** Structure yes, numbers no. Tyre slip, actuator
delay, slopes and a real speedometer would need identification, and the safety
case would need redundancy that a single camera does not give.
