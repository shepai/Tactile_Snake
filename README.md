# softsnake

A MuJoCo simulation of the modular tactile snake. The defaults match the
physical **v0.5 continuum module** in [`physical robot/`](physical%20robot/):
a tendon-driven bending body under a printed TPU skin whose 360 triangular
tiles are each a taxel, seen from inside by two fisheye cameras.

![16-module snake](docs/large_snake.png)

![snake](docs/snake_render.png)

![module and camera views](docs/module_cutaway_tactile.png)

*Left: one module tilted 20° with the skin cut away (tendons yellow, spring
columns grey, spacer rings blue). Right: synthetic fisheye frames from the
rear-ring and pod cameras, at rest, pressed and bent.*

## Install

```bash
pip install -e .            # numpy + mujoco
pip install -e ".[gym,test]"
pytest -q tests             # offline tests need only numpy; the rest need mujoco
```

## Quick start

```bash
python -m softsnake                                   # viewer, sidewinding
python -m softsnake --gait lateral --terrain pegs     # undulate through pegs
python -m softsnake --gait rectilinear                # peristaltic (body shortening) wave
python -m softsnake --material tpu70a                 # softer skin preset
python -m softsnake --sensorised 0,2,4                # skin on some modules only (faster)
python -m softsnake --export snake.xml                # write the MJCF only
python -m softsnake --headless 5 --out run            # no viewer, saves tactile PNGs

python examples/press_test.py --module 1              # indenter calibration sweep
python examples/crawl_record.py --terrain pegs        # tactile dataset while crawling
python examples/gym_random.py                         # Gymnasium smoke test
python examples/watch_random.py --tactile 1           # live viewer + both cameras (mjpython on macOS)
python examples/bend_statics.py                       # bend you get vs command (no MuJoCo)
python examples/render_preview.py                     # regenerate the images above (no MuJoCo)
python examples/render_preview.py --large 24 --only large   # an even longer snake
python -m softsnake --terrain course --difficulty 0.5        # obstacle course in the viewer
```

```python
from softsnake import SoftSnake, SnakeConfig, SceneConfig, preset

snake = SoftSnake(SnakeConfig(n_modules=6), SceneConfig(terrain="pegs"))
snake.reset()
snake.run_gait(preset("lateral"), duration=5.0)

snake.set_targets({"pan": [0.3] * 6})   # bend commands, through the robot's kinematics
snake.set_spool_targets(angles)         # or raw motor targets, (n_modules, 4) rad
snake.spool_angles()                    # motor encoders
snake.tendon_tensions()                 # [N], motor current on the robot
snake.bend_state()                      # true (pan, tilt, comp) per module (sim only)

t = snake.tactile[2]                    # module 2's skin
t.indentation(snake.data)               # (360,) metres each tile is pushed in
t.marker_pixels(snake.data, camera="ring")   # cone tips in the rear-ring camera
t.marker_image(snake.data, camera="pod")     # synthetic fisheye frame (uint8)
t.contact_forces(snake.model, snake.data)    # ground-truth force per tile
```

## Hardware → sim

The numbers come from `physical robot/params.scad` and `lib.scad` (v0.5).

| Hardware (v0.5) | Sim | Where |
|---|---|---|
| Pitch 180.5 mm: rear ring 16 + body 92 + pod 51 + coupling 21.5 | same | `ModuleConfig` |
| Screw coupling between modules | rigid (no joint) | `builder` |
| Rear ring, 3 clear spacer rings, pod | 5 rigid stations per module | `geometry.stations` |
| Bending body | 3-DoF joint (pan, tilt, comp) in the middle of each of the 4 spring gaps | `BodyConfig` |
| 4 Dyneema tendons, az 45/135/225/315, R_t 31.5 mm | spatial tendons through every station | `ActuationConfig` |
| N20 1:300 worm motors, r 3.5 mm spools, encoders | one-sided position servo on tendon length (pull only, 84 N stall). Spools slew at motor speed, slower under load | `kinematics.slew_spools` |
| 16 OD 4 springs, about 1 N/mm, free length 27 mm in 2 mm / 0.8 mm seats | passive spatial tendons, preloaded 3.5 mm (end gaps) and 4.7 mm (middle gaps) | `SpringConfig` |
| Skin printed 6 mm long, mounted compressed | the skin's axial springs rest 6 mm longer, so it pushes the rings apart. The cables are pre-tensioned (about 6.5 N with 85A) to balance springs and skin | `BodyConfig`, `ModuleConfig.pretension` |
| TPU skin: 360 tiles, 24 columns, 12.3 mm, 1.6 mm tiles, 3 mm bulge, OD 87.6 | one node per tile at its centroid (lattice laid out on the printed length, scaled onto the body), slide along the normal, contact sphere at the fold ridge, fold springs between edge-sharing tiles | `SkinConfig`, `geometry.tiles` |
| 3 mm cone markers, 30° off the axis towards the rear camera | marker at the cone tip | `geometry.tiles` |
| Rear camera + front (pod) camera, ≥180° fisheye | `ring` and `pod` cameras, synthetic equidistant fisheye | `TactileCameraConfig` |
| Skin bands in seats, flush with r 40.4 shoulders, no clamp nuts | TPU band cylinders and PETG shoulder, pod and collar cylinders, all at or below the skin | `geometry.rigid_parts` |
| Bend about 24° at full length, about 30° when 5 mm shorter | bend command limit grows with commanded shortening | `ActuationConfig` |
| TPU 95A / 85A / 70A | material presets scaled from your v0.4 95A print (2.5× / 1.1× / 0.5×) | `config.MATERIALS` |

Kinematics are the same constant-curvature map the robot uses:

    L_i = L0 - comp + R_t * (cos(b_i) * pan - sin(b_i) * tilt)
    spool_i = (L0 - L_i) / r_spool          # 0 at the straight, pre-tensioned pose

This is `L_i = (L0 - c) - θ·R_t·cos(φ - β_i)` from the design notes, with
θ·(cos φ, sin φ) = (-pan, tilt). Zero the robot's encoders after
pre-tensioning at the straight pose, and sim and robot spool angles agree.
`tools/continuum.motor_angles` includes the pretension stretch, so it reads
a few degrees higher.

**Signs.** The snake faces +x. Azimuth 0 = +y (left), 90 = up. `pan > 0`
turns the part behind towards -y (same as the old pan servo), `tilt > 0`
lifts it, `comp > 0` shortens the body. The module has no roll joint.

## Calibrating to the real module

Numbers marked `(*)` in `config.py` are estimates. In order of impact:

1. **Skin stiffness.** The `MATERIALS` presets scale the v0.4 95A print by
   `continuum.py`'s relative stiffness. That print's own numbers are a
   bellows estimate good to ±50%. Bend a module and read tendon tension, or
   the motor current, at a few encoder poses. Then fit `skin_bend` and
   `skin_axial` so `bend_statics.py` matches.
2. **Tile stiffness** (`tile_k`): press a `tpu_coupon` tile on a kitchen
   scale, then match it with `press_test.py`.
3. **Masses**: weigh the ring, the pod and the skin.
4. **Motor speed**: `motor_rpm` at your supply voltage.
5. **Camera positions**: `ring_offset` and `pod_offset` (lens tip).

## Terrain tasks (RL)

![terrains](docs/terrains.png)

![course](docs/course.png)

`softsnake.tasks` adds goal-directed tasks on procedural terrain. Every
terrain scales with `difficulty` from 0 to 1:

| Task | Terrain | Easy (0) → hard (1) |
|---|---|---|
| `SoftSnakeOpen-v1` | flat ground, goal 2.6 m ahead | |
| `SoftSnakeSurfaces-v1` | ice (μ 0.05), smooth (0.25), carpet (1.2) and rubber (1.5) patches | 15% → 45% ice |
| `SoftSnakeRough-v1` | smoothed-noise heightfield | 1 cm → 6 cm bumps, 25 cm → 12 cm across |
| `SoftSnakeSlope-v1` | ramp up, plateau, ramp down | 5° → 20°, 8 → 25 cm high |
| `SoftSnakeStairs-v1` | steps up onto a landing, and down again | 2 steps of 3 cm → 5 steps of 12 cm |
| `SoftSnakePipeField-v1` | pipes across the route to climb over, posts to weave between | pipes 2 → 7 cm radius, 3 → 12 posts |
| `SoftSnakePipe-v1` | crawl through a pipe | ID 170 → 120 mm, straight → S-jog with 90° elbows |
| `SoftSnakeCourse-v1` | all of the above in a row, about 20 m | |

```python
import gymnasium as gym
import softsnake.tasks                    # registers the tasks

env = gym.make("SoftSnakeStairs-v1", difficulty=0.3, curriculum=True)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["progress"], info["segment"], info["success"]
```

- **Route and reward.** Each terrain has a route: a centre line from behind
  the spawn to the goal. Reward is the metres the centre of mass gains along
  it, per second. Subtracted from that: a control cost, a cost for pulling
  above the motors' rated torque, and an optional cost for straying from the
  route. Reaching the goal adds `success_bonus`.
- **Episodes end** at the goal, or when the head leaves the route. Leaving
  the route means falling off the side of the stairs, or being outside the
  pipe in the pipe section, so going *around* the pipe doesn't count. They
  are also truncated after `max_steps`, which defaults to finishing at
  3 cm/s, or after 20 s with no progress.
- **Observations** add `"command"` to the usual robot-side signals: a
  heading to a point 0.5 m along the route, in the head frame, plus how much
  of the route is left. On the robot, a joystick or planner could give the
  same heading. `"route_ahead"` (the route's height 0.2–1 m ahead, and the
  lateral offset) is privileged, for critics or teachers.
- **Randomisation.** A new terrain seed every `rebuild_every` episodes (10
  by default; recompiling takes a second or two). Every episode also gets
  spawn yaw and sideways offset, ±20% friction and ±10% motor speed.
- **Curriculum** (`curriculum=True`): difficulty steps up by 0.1 when the
  success rate over the last 20 episodes reaches 70%, and down when it falls
  to 20%. You can also call `env.set_difficulty(d)`, or pass
  `reset(options={"difficulty": d})`.
- **Custom courses.** Join segments with `+`: `terrain="rough+stairs+pipe"`.
  The same names work in the viewer (`python -m softsnake --terrain pipe
  --difficulty 0.8`) and in `SceneConfig(terrain=...)`.

```bash
python examples/task_baseline.py --terrain stairs --difficulty 0.2   # steered serpenoid gait, no learning
python examples/train_ppo.py --terrain stairs --envs 8                # Stable-Baselines3 PPO + curriculum
python examples/render_terrains.py --difficulty 1.0                   # the previews above (no MuJoCo)
```

### Training runs: progress bar and videos

`pip install -e ".[rl]"`, then `python examples/train_ppo.py --terrain pipe`.
Each run gets its own folder:

```
runs/ppo_pipe_20261209-2100/
    PPO_1/                        TensorBoard: rewards, losses, task/*, video/*
    checkpoints/                  model + VecNormalize every --save-every steps
    videos/step_0000000000.mp4    the policy at the start,
    videos/step_0000100000.mp4    every --video-every timesteps,
    ...                           and at the end
    videos/videos.csv             progress, success, difficulty, return of each video
    final.zip, vecnormalize.pkl
```

- **Videos.** Each video is a deterministic run of the current policy,
  using the training observation normalisation. It runs on a fixed terrain
  and spawn (`--video-seed`), so videos are comparable over time, at the
  curriculum's current difficulty.
  - **Camera:** the tracking camera follows the middle module.
  - **Overlay:** step count, time, route progress, segment and difficulty,
    with the outcome (success, off route, time limit) held on the last
    second.
  - **Skin:** a strip of the sensorised modules' skin-camera images
    (`--no-video-tactile` hides it).
  - **Options:** `--video-every`, `--video-seconds`, `--video-fps`,
    `--video-size 720x1280`, `--video-distance`, `--video-format gif`.
- **Progress bar** (tqdm): steps/s and ETA, mean return, success rate, route
  progress, difficulty and the number of videos. Video messages print above
  it. Without tqdm it prints a line every 30 s; `--no-progress` turns it off.
- **Headless machines.** MuJoCo needs an offscreen GL backend to render.
  The script sets `MUJOCO_GL=egl` when there's no display; set
  `MUJOCO_GL=osmesa` yourself if EGL isn't available. A failed video prints
  a warning and training carries on.
- **Other trainers.** The callbacks are in `softsnake.training`
  (`ProgressCallback`, `VideoCallback`). The recorder itself,
  `softsnake.video.record_episode` + `write_video`, works with any policy
  function, so you can use it outside SB3 too.

**Cost.** A sensorised module has about 370 DoFs (360 tiles). For training,
use fewer modules and skin on some of them: `train_ppo.py` defaults to 4
modules with skin on the front two. Or put no skin on any module
(`sensorised=[]`) and add it once a gait works.

## Gymnasium

`SoftSnake-v1` (`softsnake.env.SoftSnakeEnv`):

- **Actions.** `action_mode="bend"` gives pan, tilt and comp per module, in
  [-1, 1], scaled to ±30° and 0–10 mm, and clamped to 24° at full length.
  `"spool"` gives 4 raw motor targets per module.
- **Observations.** By default only what the robot measures: encoders,
  tendon tension, head IMU, and tactile (`"indentation"`, `"displacement"`,
  or `"markers"`, which is both cameras' pixel coordinates). Add `"bend"`
  or `"head_vel"` for privileged (sim-only) state.
- **Reward.** COM velocity, minus a control cost, minus a cost for pulling
  above the motors' rated torque.
- **Control step.** 20 ms (`frame_skip=20` at a 1 ms timestep).

## Things the sim shows about the design

From `examples/bend_statics.py`, bending towards one tendon. The skin numbers
are ±50%.

| Skin | Bend reached for a 24° command | Peak tendon pull | 30° command |
|---|---|---|---|
| 85A (default) | 22.9° at full length | 20.7 N (rated 21 N) | 25.5 N, over rated |
| 70A | 23.4° | 13.2 N | 16.4 N |
| 95A | 21.6° | 37 N, over rated from about 15° | needs the 1:1000 N20s |

- **v0.5 fixes v0.4's bend–shortening coupling.** The longer springs and the
  6 mm skin pre-compression raise the pretension to about 6.5 N. The
  opposite tendons stay taut, so the module bends without shortening. (In
  v0.4 they went slack at about 10°.)
- **The skin carries the load on flat ground.** It's the outermost surface
  (OD 87.6 against an 80.8 mm shoulder), so the bottom tiles take the
  module's weight.
- **Bending moves the markers.** The stations carry the tiles, so a bend
  moves the markers just as on the robot. Subtract a baseline indexed by
  the encoder pose before reading contact.

## Model details

- **Frames.** The head is the root (free joint). Each module's frame is at
  its front mating face; modules extend towards -x. With
  `pod_end="front"` (default) the motor pod faces the head; `"rear"` flips
  the module.
- **Joint stiffness.** Joint stiffness holds the skin's share only. The
  springs are explicit, and the fold springs' contribution is taken off
  the joints, so the whole body keeps the calibrated stiffness.
- **Collision bits.** Robot geoms never collide with each other. They do
  collide with the world: floor, pegs, rubble, texture bumps and the
  mocap indenter.
- **Speed.** About 370 DoFs per sensorised module (360 tiles) at a 1 ms step. Use
  `sensorised=[...]` to put skin only where you need it; the other modules
  get a plain collision envelope.
- **Stability.** The 1 ms step and the extra joint and tile armature keep
  the light spacer stations and stiff TPU tiles stable. If you raise
  `cable_stiffness` or `tile_k` a lot, raise the armatures or drop the
  timestep.
- **Synthetic images.** They ignore occlusion by the OD 4 spring columns.
  `blindspots.py` puts that at 8–16 of 360 markers, depending on the pose. LED glare and refraction in the acrylic spacers aren't
  modelled.

## Scenes

`SceneConfig(terrain=...)` takes one of:
- `flat`, `pegs` (hex peg field, 0.30 m spacing), `rubble`, or `texture`
  (a grid of bumps);
- any procedural terrain from the tasks table above, with
  `difficulty` and `seed`.

`indenter=True` adds a mocap sphere: `snake.move_indenter(pos)`, and
`snake.body_point(i, bz, az, r)` gives a point on a module's body to aim it
at.

## Gaits

`preset(name)` returns a serpenoid gait: `lateral`, `sidewinding`,
`rolling`, `vertical`, `rectilinear` or `still`. Any callable
`f(t, n_modules) -> {"pan", "tilt", "comp"}` works too. The presets stay
inside the 24° bend limit and under 80% of the motors' no-load tendon speed
(about 37 mm/s). Friction is isotropic, so on flat ground use sidewinding,
rolling or rectilinear. None of the gaits are tuned for speed yet.
