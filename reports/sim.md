# Can networks trained on real photographs read the game?

Measured on 28 Dec 2026 with the final weights:

    python -m sim.measure_perception capture --scenarios town curves highway --every 16
    python -m sim.measure_perception score      # writes reports/sim.json

270 frames (town 61, curves 80, highway 129), seed 0. No game picture was ever used
for training. Truth comes from the game's own class and object picture
(`Views.captureTruth`), which is pixel-exact.

## Segmentation, IoU

| | road | lane marking | undrivable | movable |
|---|---|---|---|---|
| town | 0.918 | 0.676 | 0.973 | 0.762 |
| curves | 0.921 | 0.651 | 0.980 | 0.842 |
| highway | 0.917 | 0.626 | 0.974 | 0.399 |
| all | 0.918 | 0.646 | 0.976 | 0.748 |

Road scores as high as on held-out real photographs (0.874 there). "Movable" is low on the
highway, where the cars are far away and only a few pixels high. Trees are left out of the truth
picture; they count as "undrivable" together with what is behind them.

## Detection, found / present

Objects at least 8 px high and 60 % visible; a hit needs IoU >= 0.4.

| | 0-10 m | 10-20 m | 20-30 m | 30-40 m | 40-60 m | 60-100 m |
|---|---|---|---|---|---|---|
| car | 6/6 | 9/9 | 9/9 | 14/15 | 32/43 | 41/87 |
| truck, bus | - | 1/1 | 1/1 | 1/1 | 8/9 | 5/15 |
| pedestrian | 1/1 | 2/2 | 2/2 | 0/2 | 0/6 | 0/8 |
| cyclist | - | 1/1 | 1/3 | 0/1 | 0/4 | 0/8 |
| sign | 2/2 | 4/4 | 5/5 | 2/2 | 3/3 | - |
| traffic light | 0/1 | - | 1/1 | 1/1 | 0/1 | - |

The counts are small, and neighbouring frames show the same objects: a check for gross
failure, not rates. Signs read correctly once found: 13 of 16. Light colour right: 2 of
2. False alarms of the road-user detector: 10 boxes in 270 frames.

An earlier measurement with early weights and an older look of the game gave road 0.813, lane
0.605 and movable 0.646 (town and curves only).

## Which kind of realism matters

The same 17 frames (town and curves), changed after rendering, same network
(the checkpoint of 02:06). Only the picture changes, never the network.

| change | road | lane | undrivable | movable |
|---|---|---|---|---|
| none | 0.767 | 0.626 | 0.921 | 0.738 |
| blur, sigma 0.7 px | 0.766 | 0.627 | 0.907 | 0.686 |
| blur, sigma 1.1 px | 0.780 | 0.623 | 0.896 | 0.525 |
| blur 0.7 px + noise, sigma 3 of 255 | **0.839** | 0.621 | **0.966** | **0.771** |
| brighter (gamma 0.8) | 0.780 | 0.625 | 0.922 | 0.756 |
| darker (gamma 1.25) | 0.764 | 0.623 | 0.939 | 0.734 |
| 30 % less colour | 0.759 | 0.626 | 0.935 | 0.742 |

Blur alone did not help; blur with noise did. `sim/web/js/sensor.js` therefore
adds noise of sigma 3, **without** blur. That exact combination is not in the table,
and its own effect was never measured alone: weights, colours and lights changed too.

## Speed

Headless Chrome with software WebGL, 2 shared cores, two trainings running,
640x480, lockstep, 12 frames each: empty 231, curves 264, highway 291, town
315 ms per frame. Building a scenario takes 4 to 6 s.

![Dashcam frames and the player's view](sim_sample.jpg)
