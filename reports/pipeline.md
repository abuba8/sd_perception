# Pipeline report: lanes, geometry, tracking

Numbers in `pipeline.json` come from `scripts/evaluate_lanes.py` with the final
`weights/segmentation.pt` unless marked otherwise.

## 1. Fitting alone, exact truth
`python scripts/evaluate_lanes.py synthetic --samples 200`: lanes are true circular arcs drawn as
perfect masks for the game camera; offset +-0.8 m, heading +-0.1 rad, R > 50 m unless noted. Mean
absolute error of the centreline, first frame, no smoothing. 200 scenes per row.

| scene | 5-15 m, mean (p95) | 15-25 m, mean (p95) |
|---|---|---|
| solid + dashed | 0.004 (0.008) | 0.012 (0.028) |
| both dashed | 0.016 (0.091) | 0.017 (0.072) |
| bends down to R = 25 m | 0.015 (0.042) | 0.054 (0.189) |
| heavy noise | 0.008 (0.019) | 0.016 (0.041) |
| only the solid line | 0.003 (0.008) | 0.011 (0.025) |
| only the dashed line | 0.032 (0.163) | 0.028 (0.104) |
| stop line across | 0.004 (0.009) | 0.012 (0.027) |
| zebra crossing | 0.005 (0.010) | 0.011 (0.026) |
| no paint, road edges | 0.278 (0.321) | 0.379 (0.482) |

The last row is mostly the assumed 0.2 m shoulder against 0.4 m in the scenes.

## 2. Network + fitting on held-out photos
`python scripts/evaluate_lanes.py comma10k --samples 200`: 200 random photos of the comma10k
validation split. The lane from the network's mask is compared with the lane from the hand-drawn mask.
44 photos have no clear two-line lane in the label and are left out. Of the other 156: **153 same lane,
3 a different lane, 0 missed**. In the same-lane photos the centrelines differ by **0.027 m** at 5-15 m
(p95 0.077, n = 147) and 0.027 m at 15-25 m (p95 0.072, n = 132). This is agreement with the label, not
absolute accuracy: both share the camera model, whose pitch was fitted on the label.

## 3. Camera angle found while driving
`python scripts/evaluate_lanes.py pitch --samples 60`: comma.ai calib_challenge, 12 s per drive at 5 Hz,
starting from 0 deg.

| drive | true pitch | found |
|---|---|---|
| 0 motorway, dusk | 1.93 | 1.97 |
| 1 motorway, night | 3.51 | 3.59 |
| 2 suburban, little paint | 1.84 | 1.21 |
| 3 city, night | 1.35 | 1.36 |
| 4 town street | 0.72 | 0.76 |

0.6 deg is about 3.5 m of distance error at 20 m. comma10k and these drives come from the same company's
cars, so footage may be similar to training data.

## 4. In the game (early segmentation checkpoint)
Lane centre against game truth, car steered by truth: 0.049 m mean on "curves" and 0.052 m on "town"
(p95 0.13 and 0.29), 5-20 m ahead, 99 frames each.

## 5. Real clips: how often is a lane read from paint? (early segmentation checkpoint)
Frames at 5 Hz. Availability is not correctness. The classical detector was given the *true* pitch on
calib0-4; the learned one had to find it.

| clip | frames | learned | Canny + Hough |
|---|---|---|---|
| project | 250 | 100 % | 62 % |
| challenge | 80 | 100 % | 51 % |
| harder | 235 | 95 % | 74 % |
| calib0 | 100 | 100 % | 41 % |
| calib1 | 100 | 100 % | 26 % |
| calib2 | 100 | 96 % | 9 % |
| calib3 | 100 | 94 % | 46 % |
| calib4 | 100 | 74 % | 0 % |
| calib6 | 100 | 100 % | 0 % |
| calib9 | 100 | 93 % | 0 % |
| hybridnets | 40 | 100 % | 72 % |
| yolop | 45 | 100 % | 4 % |

Seen in contact sheets of 12 frames per clip (nine clips checked: the three Udacity ones, calib2, 3, 4, 9,
and yolop/hybridnets):
- **project_video:** right in every frame looked at, also on the pale bridge.
- **challenge_video:** follows the yellow line, not the tar seams; under the bridge the shape is a guess.
- **harder_challenge_video:** good in most bends; weak in glare (42 s), where only one line is left.
- **calib2 (suburb):** first frame wrong until the pitch is found; faint paint, often one line only.
- **calib3 (city, night):** good between junctions; on zebra crossings it falls back to memory or one line.
- **calib4 (town):** crossing a wide junction there is no paint and the lane becomes memory, then a weak
  guess (confidence below 0.3).
- **calib9 (snow):** good; takes the edge of the snow bank for the left line.

## 6. Speed
Two trainings running, 2 cores, 1 thread, 1164 px wide, 20 frames: detection 264 ms, signs 190 ms (mean
over all frames, run on every 2nd), segmentation 107 ms, lanes + tracking 51 ms: 612 ms per frame. Not measured
on an idle machine or a GPU.

## Known weaknesses
- Flat road assumed: distances are wrong on hills and while braking.
- Camera yaw is not estimated. A camera turned by 3 deg (calib2, calib4) shifts the straight-ahead direction
  by the same 3 deg, which matters for "clear ahead" but not for the drawn lane.
- YOLOP, HybridNets and Tokyo clips: cameras unknown, distances are rough.
- No metric check of object distance or closing speed on real footage: none of the clips has truth.
- MiDaS depth runs (three frames looked at) but is not used.
