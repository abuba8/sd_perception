# Closed-loop driving

The controller drives the game in lockstep (one command per 0.1 s of game time).
All numbers are measured by the game. An episode ends at the end of the route or
at the first collision. Written by `scripts/evaluate_driving.py`.

## Vision: camera and speedometer only

Code `2bc07f9`, weights `6ce16acf27`, sign reading on, networks on every 3. frame, 356 ms per image.

| scenario | seed | ended by | route | mean km/h | lateral RMS / max (m) | out of lane (s) | collisions | stop signs run | red lights run | speeding (s) | jerk RMS (m/s3) | emergency brakes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| curves | 31 | finished | 100% | 46 | 0.06 / 0.17 | 0.0 | 0 | 0 of 0 | 0 of 0 | 0.0 | 0.5 | 0 |
| curves | 32 | finished | 100% | 46 | 0.06 / 0.17 | 0.0 | 0 | 0 of 0 | 0 of 0 | 0.0 | 0.5 | 0 |
| empty | 31 | finished | 100% | 47 | 0.02 / 0.04 | 0.0 | 0 | 0 of 0 | 0 of 0 | 0.0 | 0.3 | 0 |
| empty | 32 | finished | 100% | 47 | 0.02 / 0.04 | 0.0 | 0 | 0 of 0 | 0 of 0 | 0.0 | 0.3 | 0 |
| highway | 31 | finished | 100% | 41 | 0.01 / 0.02 | 0.0 | 0 | 0 of 0 | 0 of 0 | 0.0 | 0.7 | 0 |
| highway | 32 | finished | 100% | 39 | 0.01 / 0.02 | 0.0 | 0 | 0 of 0 | 0 of 0 | 0.0 | 0.6 | 0 |
| town | 31 | finished | 100% | 27 | 0.04 / 0.18 | 0.0 | 0 | 0 of 1 | 0 of 1 | 0.3 | 1.6 | 0 |
| town | 32 | finished | 100% | 26 | 0.04 / 0.18 | 0.0 | 0 | 0 of 1 | 0 of 1 | 0.3 | 1.9 | 0 |

Finished: 8 of 8 runs, 8 of them without running a stop sign or red light.
