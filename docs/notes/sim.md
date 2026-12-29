# Notes: the driving game (`sim/`)

## 1. What it is for

The driving stack looks at a camera picture and answers with steering, throttle
and brake. To test that answer, something must *react* to it: the next picture
has to depend on the last command. That is called **closed loop**. A recorded
video cannot do it (open loop): if the controller steers a bit wrong, the video
carries on as if nothing had happened, and errors never build up.

    game -- 640x480 JPEG + speed --> perception --> control -- command --> game
      \--- ground truth ("gt") ----> scorer only

The networks saw only real photographs in training. The game therefore has two
jobs: behave like a car, and *look* enough like a photograph.

## 2. Tour of the code

| File | Job |
|---|---|
| `sim/bridge.py` | web server, WebSocket, headless Chrome, blocking `SimBridge` API |
| `sim/browser.py` | finds Chrome; flags for machines with and without a GPU |
| `sim/play.py` | only opens the game for a human |
| `sim/measure_perception.py` | how well do the networks understand the game's pictures |
| `sim/tools/convert_assets.*` | turns the downloaded models into the small files in `assets/` |
| `sim/web/js/scenarios.js` | **all scenarios as data**; start here to change something |
| `variation.js` | what the seed changes in the traffic |
| `route.js` | the road's centre line, conversion world <-> road coordinates |
| `vehicle.js` | the ego car's physics |
| `actors.js` | other road users |
| `ground.js`, `scenery.js`, `signs.js`, `sky.js`, `textures.js` | what everything looks like |
| `world.js` | one loaded scenario and its clock |
| `views.js`, `sensor.js` | cameras, truth picture, camera-sensor imitation |
| `truth.js` | the `gt` dictionary and collisions |
| `net.js`, `keyboard.js`, `hud.js`, `main.js` | socket, keys, display, entry point |

No build step: the browser loads the ES modules directly, three.js is a local
copy, so the game runs offline.

    python -m sim.play --scenario curves      # drive yourself: WASD or arrows

Keys: M autopilot/manual, C camera, R restart, 1-4 scenario.

```python
from sim.bridge import SimBridge
from perception.types import ControlCommand

with SimBridge(scenario="town", seed=0) as sim:        # lockstep, headless
    obs = sim.reset()
    while not obs.done:
        obs = sim.step(ControlCommand(steer=0.0, throttle=0.3))
```

## 3. Concepts

### 3.1 Coordinates

World and vehicle frame: x forward, y **left**, angles counter-clockwise.
three.js uses Y up, so world (x, y) at height h becomes (x, h, -y). A heading
theta is then simply `rotation.y = theta`. Keeping the conversion in a few places
(`QuadBuilder.vertex`, `Traffic.place`, `World.#stand`, `Views`) avoids sign errors.

**Road coordinates (s, d)**: s = metres along the route, d = metres to the left
of the ego lane's centre. A car in the next lane is "d = 3.7", a line "d =
-1.75". `Route.at(s, d)` converts to the world, `Route.project(x, y, hint)` back.

### 3.2 A road is a curvature function

A route is a list of `[length, radius]`. Curvature is k = 1 / radius. Integrating
twice gives the road: heading theta(s) = integral of k ds, then x = integral of
cos(theta) ds, y = integral of sin(theta) ds (`Route`, 0.5 m steps). Between
segments k changes along a straight ramp (a *clothoid*). A jump in curvature
would ask the driver to turn the wheel in zero time.

At offset d, one metre of route is (1 - k d) metres of road: the inside of a bend
is shorter. Both `Route.project` and `Traffic.#move` need this factor.

### 3.3 The bicycle model (`Vehicle.step`)

Merge both wheels of an axle. With the front wheel at angle delta and no
slipping, the car drives a circle of curvature tan(delta) / L, L = 2.7 m:

    theta' = v tan(delta) / L      x' = v cos(theta)      y' = v sin(theta)

Limits make it a car: the wheel angle changes by at most 0.6 rad/s; engine
acceleration is min(3 m/s^2, 55 W/kg / v); rolling (0.15 m/s^2) and air drag
(0.0004 v^2) slow it down; brakes give at most 8 m/s^2; lateral acceleration
v^2 k is capped at 7.5 m/s^2, so an overly fast car runs wide. The model is wrong
near the limit of grip (no slip angles, no weight transfer), which calm driving
never reaches.

### 3.4 The camera is a pinhole

fx = 320 / tan(65 deg / 2) = 502.3 px. A ground point X metres ahead and Y metres
left appears at u = 320 - fx Y / X, v = 240 + fx 1.22 / X. So the ground is
visible from 1.22 * 502 / 240 = 2.6 m on, and the horizon is row 240. A test
(`test_camera_matches_the_contract`) looks for the painted edge lines exactly
where this formula puts them: it ties the game to `configs/cameras/sim.yaml`.

### 3.5 Lockstep and determinism

Perception takes a second or so per frame on a CPU. At 13 m/s in real time the
car would be blind for 13 m. **Lockstep** stops the world until the command
arrives, then advances it by exactly dt (0.1 s = 5 physics steps of 0.02 s). The
result no longer depends on the computer's speed.

Repeatability needs more: no `Math.random()` (`rng.js`), no wall clock in the
simulation, even the sensor noise is derived from simulated time. The test
`test_same_seed_and_commands_repeat_exactly` compares the ground truth and
**every pixel** of two runs. Between different GPUs, pixels may differ slightly.

**Realtime** mode follows the wall clock and uses the latest command. Frames that
Python was too slow to fetch are dropped: a controller needs the newest picture,
not every picture. A watchdog brakes at 50 % when Python falls silent: after 1 s,
or after 3 times the usual time between commands if Python is merely slow, at
most 6 s. Below 3 commands per second `SimBridge` logs a hint to use lockstep.
Take it: at 2 Hz and 13 m/s the car drives 6.5 m per command, blind. A machine
without a GPU cannot do realtime (4 frames in 12 s here).

**Seeds** (`variation.js`): the seed shapes the scenery *and* the traffic: start
position and speed of cars, the moment and pace at which the pedestrian crosses,
the phase of the traffic light, where cars are parked. Seed 0 is the layout as
written in `scenarios.js`. Tune on some seeds, report on others.

### 3.6 Other drivers: the Intelligent Driver Model

`idmAcceleration` (Treiber 2000): a driver wants speed v0 and a gap
s* = s0 + v T + v (v - v_lead) / (2 sqrt(a b)); the acceleration is

    a [ 1 - (v / v0)^4 - (s* / gap)^2 ]

First term: get up to speed. Second: keep distance. One smooth formula covers
free driving, following and stopping. A red light is simply a standing obstacle
at the stop line. The ego car counts as a leader too, so others brake for it.

### 3.7 Collisions: separating axis theorem

Two convex shapes do not touch exactly if there is a direction in which their
shadows do not overlap; for rectangles only the 4 edge normals need checking
(`overlap` in `truth.js`).

## 4. Making it look real, cheaply

The budget was 400 ms per frame **without a GPU**; measured 231-315 ms.

- **Texture is function.** A flat grey plane is not asphalt to a network.
  `asphaltTexture` has grain and stones; vertex colours add oil stains, wheel
  tracks and resurfaced sections; cracks are a separate see-through layer; paint
  is worn (`paintLineTexture`).
- **Billboards.** A tree is one picture on a card that turns towards the camera
  (2 triangles instead of tens of thousands). In the shadow pass it faces the sun.
- **Level of detail.** Road further than 100 m away uses a coarse mesh.
- **One shadow map** (1024 px over 76 m) travels with the car and moves in whole
  texels, otherwise shadow edges shimmer.
- **Haze.** Distant things fade towards the horizon colour, as in air.
- **Camera imitation** (`sensor.js`): noise of 3/255. Renderers make noise-free
  pixels, sensors do not. On 17 frames, noise together with a slight blur raised
  road IoU from 0.77 to 0.84 without touching the network; blur alone did nothing
  (`reports/sim.md`). The game adds only the noise (see bug 10).

Is that cheating? Making the game more like reality is fair: we change the test
track, not the student. Training on game pictures would not be: a good result in
the game would then say nothing about real roads.

**Truth pictures.** `Views.captureTruth` draws the same scene once more with flat
colours: red channel = class, green channel = object number. No anti-aliasing,
no tone mapping, into a plain texture, so the numbers arrive exactly. Per-pixel
labels that would take a human an hour cost one extra render.

## 5. Why this design

- **Own game or an existing one?** Closed web games show no speed, cannot be
  paused per frame and give no ground truth. CARLA has everything but needs a
  GPU and about 20 GB. Our own costs about 3000 lines and does just what we need.
- **Browser or Python renderer?** A browser is on every computer, uses its GPU
  and is a user interface for free. Price: a socket between game and stack.
- **One binary message per frame**: length, JSON, JPEG together. With two
  messages, a frame could be paired with the telemetry of another.
- **Threads.** The server runs on an asyncio loop in a background thread, so the
  user writes a plain `for` loop. A `Condition` guards the only shared data.
  Playwright gets its own thread because its blocking API must stay in one.
- **Security.** The server binds to 127.0.0.1, but any website open in the
  browser can send requests there. `_Server._route` therefore checks `Origin`
  (other sites) and `Host` (DNS rebinding), and refuses paths outside `sim/web`.

## 6. Bugs we really had

1. **1500 ms per frame.** Guess: expensive pixels (shadows, texture filtering).
   Measuring by switching things off one at a time showed: even the simplest
   material cost the same, but hiding the ground saved 750 ms. So it was the
   *number of vertices*: the asphalt had a column every 0.45 m along the whole
   route. Detail levels halved the time. Lesson: measure before optimising.
2. **Environment reflections on grass.** `scene.environment` was applied to every
   material, not only car paint. Setting `envMap` on the vehicles alone made
   frames cheaper.
3. **Squashed digits on signs.** Text was drawn at a font size of 0.5 px in a
   scaled canvas; Chrome's `measureText` is useless at that size. Now drawn at
   200 px and scaled down (`fitText`).
4. **Zebra-striped people and a pickup in camouflage.** glTF counts texture
   coordinates from the top, OBJ and FBX from the bottom (`flipY`); the pickup had
   *three* numbers per texture coordinate where two were assumed.
5. **Cars without red tail lights.** Their textures use the alpha channel as a mask
   for body paint; the browser multiplied colour by alpha, so lamps turned black.
   The mask is now used for its purpose: painting cars in several colours
   (`paint_skin`).
6. **`Cannot set properties of null`** in the first second: the drawing loop saw the
   new world before the player's car had been downloaded. Everything is now loaded
   before `world` is replaced.
7. **The light nobody could see.** The signal stood 1.2 m behind the stop line.
   The camera of a waiting car sees only 32.5 degrees to the side, so the light
   left the picture and the car could never learn that it had turned green. It now
   stands 4.5 m behind the line. This was a mistake in the *world*, not the stack.
8. **Old frames after a restart.** In realtime mode the last picture of the old
   world could be returned after `reset`. The buffer is now emptied after the
   answer to `reset`, not before.
9. **Depth fighting** was avoided rather than suffered: paint, cracks, asphalt and
   grass lie 3 to 40 mm apart in height (`LAYER` in `ground.js`).
10. **The blur that never was.** `sensor.js` also set the canvas property `filter =
   "blur(0.7px)"`. A review pointed out that Safari ignores it. Comparing pixels
   with a hand-written blur showed more: our headless Chrome ignored it as well, so
   no frame had ever been blurred. All driving results were made without blur, so
   the line was deleted, which changes no pixel. Lesson: check that an effect has
   an effect.

## 7. Conventions worth knowing

- `lateral_offset_m` is measured at the camera's ground point. The front bumper is
  2.05 m ahead of the camera (`VEHICLE.frontAhead - cameraAhead`).
- `next_stop_line_m` and `lead_distance_m` are measured from the camera too;
  `lead_distance_m` goes to the nearest face of anything in our lane.
- The traffic light stands 4.5 m, the stop sign 2.5 m **beyond** the stop line, so
  stopping "at the sign" is too late.
- `light_state` is that of the next light ahead, even if a stop sign comes first.
- `done` means end of route or collision; the world then stands still.
- `Observation` has two extra fields: `manual` (a human drives) and `episode`
  (changes when someone presses R; the controller should then be reset).

## 8. Knobs

| Want | Change |
|---|---|
| another road, traffic, signs | `scenarios.js` |
| light, sky, haze | `SUN_DIR`, `buildLights`, `HAZE` in `sky.js`; fog in `world.js` |
| exposure | `toneMappingExposure` in `views.js` |
| camera noise | `NOISE` in `sensor.js` |
| car behaviour | `VEHICLE` in `vehicle.js` |
| speed on weak machines | `LOD_AT` in `ground.js`, tree density in `scenarios.js`, shadow size in `sky.js` |
| another Chrome (window and headless) | environment variable `SIM_CHROME` |

## 9. Limits

Flat ground, dry daylight, one weather, no turning at junctions, no priority rules
at the crossing roads (they are empty), kinematic tyres, a rider who does not
pedal, few car models. Trees are missing from the truth picture. The game was
tested here on Linux with software rendering; macOS and real GPUs are untested.
Success in it shows that the loop works, not that the stack is safe on a road.

## 10. Questions and answers

**Why is a closed-loop test needed if every network has a good test score?**
Small errors change the next input. A lane estimate that is always 10 cm off is
invisible in IoU but puts the car on the line. Delay and oscillation exist only in
the loop.

**What is the domain gap?** The difference between training and test distribution,
here photograph against rendering. We measured it (IoU on game frames), found
that the lack of camera noise was probably part of it, and reduced it on the game's side.

**Why not train on game images with their free, perfect labels?** It would work
in the game and prove nothing outside it. Synthetic data can help in practice if
it is mixed with real data and the *test* is real.

**Why does lockstep make results reproducible, and what does it hide?** Time
advances only with commands, so the computer's speed plays no role. It hides
latency: a real car moves while the network thinks.

**Why physics steps of 0.02 s if frames come every 0.1 s?** Integration errors and
missed collisions shrink with the step; at 30 m/s a car moves 0.6 m per step
instead of 3 m. A fixed step also makes results independent of the frame rate.

**What does a kinematic bicycle model leave out?** Tyre slip, weight transfer,
suspension. It is good for lateral accelerations up to roughly 3 to 4 m/s^2;
beyond that a dynamic model with tyre forces is needed.

**How do you know that the simulated camera matches the assumed one?** Paint a line
at a known place, compute its pixel with the pinhole formula, and check that it is
there. That is a test in `tests/test_sim.py`.

**How is ground truth kept away from the controller?** It travels in `obs.gt`, a
separate field that only the scorer reads. `EgoState` has the speed and the time
and nothing else.

**Why can a website attack a server on 127.0.0.1, and what stops it?** The browser
itself runs on your machine and can reach local ports on behalf of any page.
Checking `Origin` and `Host` rejects them.

**How would you make this test harder in a useful way?** Rain, night, low sun, worn
or missing lines, cut-ins, occluded pedestrians, camera pitch while braking; and
random variations of each scenario, to report success rates instead of one run.
