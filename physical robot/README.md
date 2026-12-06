# Tactile Snake – continuum module (v0.4)

Each module has four parts:
- **Tendon drive:** four tendons, each pulled by an N20 motor spool.
- **Spring reset:** springs around each tendon push the module back to straight.
- **Skin:** one continuous skin over the whole bending body, read from the inside by a camera at each end.
- **Coupling:** a hollow screw coupling that carries all the cables to the next module.

The whole body between the rings bends. Four tendons give bending in any direction plus shortening, which is the extra degree of freedom Neumann & Burgner-Kahrs use for follow-the-leader motion.

![skin](render_tri.png)

```
 z=0      10.5        36.5                         128.5            173.5   199
  | socket | clamp+land |====== bending body (92) ======| land + pod    | plate|hub+collar|
  rear ring: camera,       4 tendons in spring columns    front camera,   screw-out, hollow,
  LEDs, female thread      3 clear spacer rings           4 x N20 spools  keyed, O-ring face
                           TPU triangle-tile skin over everything
```

The module pitch is **188.5 mm**. The spinning collar screws into the next module's socket without either module turning. It is keyed and has a face O-ring, and the cables pass through the middle.

## How it works

| Item | Choice | Why |
|---|---|---|
| Tendons | 0.8 mm Dyneema at 45/135/225/315°, r = 31.5 mm | Close to the wall, and each one sits behind a fold line of the skin |
| Reset | One compression spring per tendon per gap: 4 gaps × 4 tendons = 16 springs, k ≈ 1 N/mm, about 3 mm preload | The springs return the module to straight and keep the tendons taut. The tendon runs through the middle of its springs, which stops them buckling |
| Spacers | 3 rings, 3 mm thick, r 27.5–35.5 | Keep the tendons at a constant radius. **Clear acrylic** (`stl/spacer_ring.dxf`): opaque rings would hide half the skin |
| Motors | 4 × N20 worm gearmotor with encoder (1:300) | Self-locking, so a pose holds with no power. They sit in the pod, out of both cameras' view |
| Spools | r 3.5 mm on a 3 mm D shaft, M2 grub screw | |
| Cameras | Rear camera in the rear ring, front camera in the pod looking back, **≥180° fisheye** on both | See *Blind spots* below |
| Wires | Sheath at az 0 (also behind a fold line), service loop in the pod, out through the hub bore | All cables pass through the coupling centre |

## The skin: printed TPU triangle tiles

TPU 95A is about 250 times stiffer than silicone, so it can't stretch to follow a bend. The skin instead gets its movement from its shape:

- **The inside is flat:** 1.2 mm triangular tiles, each with a raised cone marker tilted 45° towards the rear camera. There are 144 tiles, and each one is a taxel.
- **The tiles are joined by thin V-shaped folds that stand out from the surface:** 4 mm wide, 2.7 mm tall, with a 0.5 mm wall. Each fold has spare material, so the skin bends by folds opening on the outside of the bend and closing on the inside. The TPU itself barely stretches.
- **One set of folds runs along the body.** These let individual tiles press in, which keeps contact local. The other two sets run at ±60° to the body and do the bending.
- **No fold runs around the body,** so the whole skin prints front end down without supports. The worst overhang is 44°.
- **Tiles 18.4 mm, 16 around the body.** That number puts all four tendons and the wire sheath directly behind fold lines, so no tile ever sits behind a spring.
- **The inside bulges 3 mm at mid-body.** That makes the OD across the folds 89 mm, which matches the sim bulb (90 mm).

Numbers from `tools/continuum.py` (`TriSkin`):

| | 95A, 0.5 mm folds | 85A, 0.5 mm folds |
|---|---|---|
| Max bend (fold travel: 19 mm opening, 22 mm closing) | about 29° | about 29° |
| Tendon pull at 10° | 12 N | 8 N |
| Tendon pull at 20° | 21.5 N | 13 N |
| Tendon pull at 25° | 26 N | 15.5 N |

Tendon pull includes the springs. The 1:300 N20 is rated about 21 N at this spool, with 84 N at stall.
- **With 95A,** bends up to about 20° stay within the rated torque.
- **For the full range,** use 85A TPU, or the 1:1000 gearbox, or thinner folds. Fold stiffness goes with wall thickness cubed, so a small reduction makes a big difference.

The skin stiffness uses a bellows formula and is only good to about ±50%. **Print `tpu_coupon` first:** two rows of tiles between rigid rings, about an hour. Press a tile on a kitchen scale, flex the coupon, and leak-test it. Then adjust any of these:
- `tri_th`: fold wall thickness;
- `tri_w` and `tri_h`: fold width and height;
- `tri_nu`: more columns give smaller tiles, more bend range and a softer skin.

**Printing and sealing:**
- 0.4 nozzle. Use one wide perimeter (0.5 mm) for the folds; the tiles and sleeves are solid.
- 20–25 mm/s, flow +3–5%, minimal retraction.
- Print in black TPU and dab the cone tips white.
- Leak-test the skin with its ends capped before mounting it. If it weeps, brush a thin coat of silicone inside.
- **Sleeves:** smear RTV silicone on each land before sliding a sleeve on. The bead locates in the groove and the clamp nut retains it.
- **Getting it on:** the sleeves have to stretch 6.7% to pass over the 80 mm clamp thread. Warm the skin in water at about 70 °C and slide it over `skin_cone` sitting on the rear ring.
- **Length:** the skin is printed at the body length, so no pre-stretch or compression jig is needed.

**Tactile processing:**
- A press tips its tile, so the cone tip moves. The tile acts as a rigid plate, which gives a cleaner signal than a soft membrane.
- Bending opens and closes the folds the same way every time, so build a baseline table indexed by the encoder pose and subtract it. The same marker motion also tells you the body's shape.
- Expect some TPU hysteresis: re-zero at the straight pose.

The **cast silicone skin** is still available (`skin_mold_*` parts, with `skin_prestretch = 0.35`, cast 35% short and stretched on, good to about 30°) if the TPU coupon turns out too stiff.

## Blind spots (tools/blindspots.py)

![camera views](camera_views.png)
![blind spots](blindspots.png)

`tools/blindspots.py` ray-traces from each lens to the inside of the skin and to every marker tip, in any pose. It assumes a 180° fisheye at 480 px.

| Setup | Inner wall seen | Markers seen | Blind tiles | Worst px per 10 mm of skin |
|---|---|---|---|---|
| Rear camera only, straight | 68% | 144/144 | 0 | 7 (front end) |
| Rear camera only, 25° bend | 70% | 136/144 | 3 | 5 |
| **Rear + front camera, straight** | **82%** | **144/144** | **0** | **16 (mid-body)** |
| **Rear + front camera, 25° bend** | **85%** | **144/144** | **0** | **15** |
| Same with OD 4 springs, 25° bend | 90% | 144/144 | 0 | 15 |

- **The front camera matters most.** On its own, the rear camera sees the far end at 5–7 px per 10 mm, which is too little to read contact there.
- **What remains hidden** is mostly the inside of the fold grooves, which aren't taxels, and the stripes behind the spring columns. OD 4 springs cut the stripes from 16% to 12%.
- Not modelled: LED glare, reflections and refraction in the clear spacer rings, and lens vignetting. Check these on the first build.

## Printing

PETG for the frame; `./export_all.sh` writes everything to `stl/`. The first export of `skin_tpu` is slow; using OpenSCAD's manifold backend helps.

| Part | Qty | Notes |
|---|---|---|
| rear_ring | 1 | Socket down, with supports only in the socket. Camera pocket, LEDs, 4 tendon anchors with tie-off windows, wire boss |
| pod | 1 | Front rim down. 4 motor pockets, bulkhead with spring seats, tendon channels, front-camera lens hole, board pocket and LEDs, M3 insert bosses |
| front_plate | 1 | Closes the motor bay |
| hub | 1 | Countersunk M3 × 3 into the plate. Face O-ring (20 × 1.5), key pin |
| collar | 1 | Slide it over the hub before bolting the hub down |
| spool | 4 | |
| spacer_ring | 3 | Clear resin, or laser cut from `spacer_ring.dxf` in 3 mm clear acrylic |
| clamp_nut_rear / front | 1 each | |
| skin_tpu | 1 | TPU, front end down, no supports |
| tpu_coupon | 1 | Print this first |
| skin_cone | 1 | PETG assembly aid |
| skin_mold_* | 1 set | Only for the silicone alternative |

## Assembly

1. Fit the camera and LEDs into the rear ring, and the front camera and its LEDs into the pod. Route the camera cables and the wire sheath, then take everything out through the hub bore.
2. Fit the motors and spools. Feed each tendon from its spool back through its channel and the bulkhead seat.
3. Build the body. For each tendon, thread spring, spacer, spring, spacer, spring, spacer, spring, then the rear-ring anchor. Thread the wire sheath through the az 0 holes. Tie the tendons off in the anchor windows, with the springs preloaded about 3 mm.
4. Put RTV on both lands. Warm the TPU skin, slide it over `skin_cone` and the rear ring, and seat both sleeve beads in their grooves.
5. Screw on both clamp nuts.
6. Power the motors, pre-tension all four tendons by about 0.3 mm, and zero the encoders. Record a straight-pose baseline image from each camera.
7. Fit the front plate, hub and collar.

## Control

```python
from tools.continuum import motor_angles
motor_angles(theta_deg=20, phi_deg=90, comp_mm=0)   # spool degrees for the motors at 45, 135, 225, 315
```

This uses constant-curvature kinematics: L_i = (L0 − c) − θ·R_t·cos(φ − β_i).

For follow-the-leader motion, each module copies the (θ, φ) of the module ahead of it after the snake has advanced one pitch. The compression c lets the body adjust its arc length; with this skin there is a few mm of it available.

## Sim changes (MuJoCo softsnake)

- Model each module as 3–4 short capsules joined by 2-DoF ball-limited hinges, plus a short prismatic joint. Take the stiffness from the `TriSkin` numbers plus the springs.
- Drive it with tendon actuators: `<spatial>` tendons through sites on the 4 spacer radii.
- Use the module pitch of 188.5 mm (the sim currently uses 142). The skin OD already matches the sim's bulb.

## Files

- `params.scad`: every dimension (`tri_*` for the skin, `front_cam`)
- `lib.scad`: geometry; the skin is built as one polyhedron from a height field, and the bent preview runs every vertex through the arc map
- `print_parts.scad`, `assembly.scad`: part selector, and a preview with bend, direction, compression and skin-type sliders
- `export_all.sh`
- `tools/continuum.py`: kinematics, packing, loads, plus `TriSkin` (bend range, stiffness, printability, marker clearance)
- `tools/blindspots.py`: camera visibility for any pose and spring size
- `tools/render_tri.py`: skin render and simulated camera images
- `tools/render3d.py`: frame-only render helper (used by the others)

**Not yet test-rendered in OpenSCAD** (there was no OpenSCAD in the build environment). The files pass static bracket and identifier checks. Values marked (*) in `params.scad` need checking against your actual motor and camera.
