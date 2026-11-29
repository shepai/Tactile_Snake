# softsnake

A MuJoCo simulation of a modular robot snake whose body is an optical tactile
sensor. Each module is a rigid core (connector flange, pan/tilt/roll servo box,
internal camera) wrapped in a soft bulb. The camera looks at markers on the
inside of the skin, like a TacTip.

![layout](docs/layout.png)

*Generated layout (4 modules, module 2 set rigid). Salmon = soft skin nodes,
black dots = markers, blue = servo box, cyan = cameras.*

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
python -m softsnake --gait rolling --modules 8
python -m softsnake --sensorised 0,2,4                # mix soft / rigid modules
python -m softsnake --shear                           # skin with shear DoFs
python -m softsnake --export snake.xml                # write the MJCF only
python -m softsnake --headless 5 --out run            # no viewer, saves tactile PNGs

python examples/press_test.py --module 2              # indenter calibration sweep
python examples/crawl_record.py --terrain pegs        # tactile dataset while crawling
python examples/gym_random.py                         # Gymnasium smoke test
python examples/watch_random.py                       # live viewer, random actions (mjpython on macOS)
```

```python
from softsnake import SoftSnake, SnakeConfig, SceneConfig, preset

snake = SoftSnake(SnakeConfig(n_modules=6), SceneConfig(terrain="pegs"))
snake.reset()
snake.run_gait(preset("lateral"), duration=5.0)

t = snake.tactile[2]                 # module 2's sensor
t.indentation(snake.data)            # (n_nodes,) metres pushed in
t.displacement(snake.data)           # (n_nodes, 3) module frame
t.marker_pixels(snake.data)          # projected marker coords + visibility
t.marker_image(snake.data)           # synthetic TacTip frame (uint8)
t.contact_forces(snake.model, snake.data)   # ground-truth force per node
```

## Model

**Frames.** The snake faces +x. The head is the root (free joint). Each
module's frame sits at its front connector, and its three servo joints are
there, so module *i*'s joints move it relative to module *i-1*. The tail is
fixed to the last module.

**Joints** (`ModuleConfig.joints`, position servos with torque limits):

| name | axis | default range |
|------|------|---------------|
| pan  | z (lateral bend)  | ±60° |
| tilt | y (vertical bend) | ±45° |
| roll | x (twist about the body) | ±90° |

Rename them or change the axes in `default_joints()`. Gaits address joints
by name.

**Soft skin.** Each bulb is a prolate spheroid covered by
`rings × nodes_per_ring` elastic nodes (default 7 × 16, hex-staggered). This
is the same idea as a tendon-connected node TacTip:

- each node has a radial slide joint with a spring and damper (the gel),
  plus optional tangential joints for shear (`SkinConfig.shear`)
- spring tendons join neighbouring nodes (the membrane), so a press spreads
  across the skin
- each node carries a contact sphere (collides with the world) and a marker
  on its inner side (seen by the camera)

**Camera.** It sits at the rear of each bulb and looks forward along the
body. At rest the markers lie 0–50° off-axis, so the default lens covers
110°.

- `marker_image` is a synthetic equidistant fisheye. Dots grow as markers
  move towards the lens.
- `render` is a real MuJoCo render that shows only the marker geom group,
  on black. MuJoCo renders pinhole only.

**Collision bits.** Robot geoms never collide with each other. They do
collide with the world: floor, pegs, rubble, texture bumps and the mocap
indenter.

## Scenes

`SceneConfig(terrain=...)`:

- `flat`
- `pegs`: hex peg field. Lateral undulation needs something to push against.
- `rubble`: random boxes
- `texture`: a grid of bumps, for texture sensing while crawling

`indenter=True` adds a mocap sphere you can drive with `snake.move_indenter(pos)`.

## Gaits

`preset(name, **overrides)` returns a serpenoid gait: `lateral`,
`sidewinding`, `rolling`, `vertical` or `still`. Any callable
`f(t, n_modules) -> {"pan": arr, "tilt": arr, "roll": arr}` works too.
Friction is isotropic, so on flat ground use sidewinding or rolling.
Lateral undulation only makes progress with pegs or rubble to push against.

## Tuning notes

- **Feel of the skin.** `normal_stiffness` sets how deep the skin indents
  under load. At 150 N/m per node, a resting module sinks about 5 mm. Use
  `membrane_stiffness` to change how far a press spreads.
- **Speed.** Defaults give about 700 DoFs for 6 modules. Fewer rings or
  nodes, or skin on only some modules (`sensorised=[...]`), speeds things up
  a lot. Shear mode triples the skin DoFs.
- **Stability.** If you make the skin much stiffer or the nodes lighter, drop
  `timestep` to 0.001 or raise `node_armature`. Contact `solref[0]` must
  stay ≥ 2 × timestep.
- **Occlusion.** The synthetic image ignores occlusion. On the real build,
  the servo box sits between the camera and the front of the bulb. Keep it
  compact and near the front connector so the camera can still see around it.
