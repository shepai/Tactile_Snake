# Tactile Snake – continuum module (v0.5)

Changes from v0.4, based on the first skin print:

| What you saw | What changed |
|---|---|
| Some ridges printed with gaps | Fold walls now lean 34° in the print (they leaned 44°, too far for TPU). Each wall is exactly one extrusion line in every slice: 0.54 mm on the diagonal folds and 0.45 mm on the folds along the body. v0.4's walls were about 0.7 mm in a slice, which slicers either drop or split. The fold tips are slightly rounded. |
| The whole skin bends instead of folding locally | Tiles are about ⅔ the size (24 columns instead of 16; 12.3 mm triangles; 360 tiles) and thicker (1.6 mm against 0.45 mm folds). The tiles stay flat and the folds take the movement. |
| The rigid parts are large around the outside of the skin | The clamp nuts and clamp threads are gone. Each end of the skin is now a **band** that sits in a recessed **seat**, butts against a **shoulder** and screws down radially. Everything rigid stays at or below the skin, so **the skin is always the outermost surface**. |

![cutaway](cutaway.png)
![skin](render_tri.png)

Module pitch is **180.5 mm**. It was 188.5 mm, and the sim uses 142 mm.

## How the skin attaches (both ends)

```
 shoulder |<--------------- seat (14 mm) --------------->|  body
  r 40.4  | band 2.4 mm thick, flush with the shoulder    |
          |   M2.5 screws (8)          O-ring 74 x 1.5   |  -> skin tiles
          |   into heat-set inserts    under the band    |
```

- **Shoulder:** the band butts against it, and its outside is flush with the band, so no step catches on anything.
- **O-ring:** sits under the band on the body side of the screws, so water coming in through a screw hole stops at the O-ring. The insert holes are blind.
- **Screws:** 8 per end, at 10/60/100/150/190/240/280/330°.
  - **Rear:** they go into the solid camera bulkhead.
  - **Pod:** they sit between the motors with at least 1.8 mm clearance, and at least 1.3 mm from the tendon and wire holes (`continuum.py` checks this).
- **Sliding the skin on:** no thread to stretch over any more. The skin slides over the springs and spacers, and the rings enter its bands from the ends.

Two more seals were missing in v0.4 and are now added:
- **Pod to front plate:** a 74 × 1.5 face O-ring. The three M3 screws there sit inside the O-ring, so they need **bonded sealing washers**; the front plate has counterbores for them.
- **Hub to front plate:** a 20 × 1.5 face O-ring inside the hub screws. The hub base is wider (r 17.5) to make room.

## The skin (printed upright in TPU)

| | v0.4 (your print) | v0.5 |
|---|---|---|
| Columns / tile size | 16 / 18.4 mm | **24 / 12.3 mm** (tendons and wires still sit behind fold lines) |
| Tiles / folds | 1.2 / 0.5 mm | **1.6 / 0.45 mm** |
| Fold | 4.0 wide × 2.7 tall | 4.1 wide × 1.5 tall |
| Fold wall lean in the print | 44° | **34°** |
| Printed length | at body length | **6 mm longer**, mounted compressed, so it bends equally in every direction |
| Bend range | about 29° | **about 24° in any direction** without shortening, about 30° with 5 mm of shortening |
| Markers | 144 cones at 45° | **360 cones**, 3 mm long, leaning 30° off the axis towards the rear camera, so they print almost vertically |
| Stiffness against your print (95A) | 1× | **95A: about 2.5× · 85A: about 1.1× · 70A: about 0.5×** |

**The trade-off you chose:** printed upright, small tiles force shallow folds, and shallow folds are stiffer. To keep the module bendable by the N20s:
- **Use 85A TPU** for this skin. It feels about as stiff as your 95A print.
- **Or use 70A** (Filaflex 70A, Recreus), which needs a direct-drive extruder.
- **Or stay on 95A** and fit the **1:1000** N20s.

The absolute force numbers from `tools/continuum.py` are only rough. Trust the comparison with your print more, and confirm it with the coupon.

**Print the coupon first** (`tpu_coupon`, two rows, about 1 hour). Press a tile, flex it, and leak-test it.

**Slicer settings against gaps:**
- 0.4 nozzle, line width 0.45–0.5.
- Turn on the **Arachne** wall generator (or "detect thin walls").
- Outer walls at 15–20 mm/s.
- About 5 °C hotter than usual for layer bonding, with the fan low.
- Minimal retraction.
- Put the Z seam at the back (az 0, behind the wire sheath).

If gaps persist, raise `tri_th` to 0.5 (0.6 mm in a slice), which makes the skin about 35% stiffer.

**Markers:** print in black and dab the cone tips white, or do a filament colour change for the last 1–2 mm of each cone.

## Blind spots (`tools/blindspots.py`, 180° fisheye at 480 px, OD 4 springs)

| Cameras, pose | Inner wall seen | Markers seen | Blind tiles | Worst px per 10 mm |
|---|---|---|---|---|
| Rear only, straight | 79% | 344/360 | 0 | 8 |
| Rear only, 25° | 81% | 341/360 | 3 | 6 |
| **Rear + front, straight** | **87%** | **344/360** | **0** | **17** |
| **Rear + front, 25°** | **91%** | **352/360** | **0** | **16** |

With 24 columns, each spring column sits only 5° from the markers next to it. OD 6 springs hide 1 marker in 5, so **OD 4 springs are now the default**.

## BOM changes from v0.4

| Item | Qty |
|---|---|
| M2.5 × 6 button-head screws (skin bands) | 16 |
| M2.5 heat-set inserts, about 3.6 mm OD × 4 mm | 16 |
| O-ring 74 × 1.5 (2 skin bands + front plate) | 3 |
| O-ring 20 × 1.5 (hub base + module face) | 2 |
| M3 bonded sealing washers (front plate) | 3 |
| Compression springs OD 4, about 1 N/mm, free length ≥ 27 mm | 16 |
| ~~Clamp nuts~~, ~~skin cone~~ | removed |

## Assembly order

1. **Rear ring:** fit the camera, LEDs and 8 inserts. Thread the four tendons through the anchor bosses and tie them off (or crimp a bead) in the windows. Fit the O-ring.
2. **Body:** thread spring, spacer, spring, spacer, spring, spacer, spring onto each tendon, and the wire sheath through the az 0 holes.
3. **Skin:** fit RTV over the rear O-ring if you want a backup seal. Slide the skin on from the front over the spring stack until its rear band butts against the rear shoulder. Fit the 8 rear screws.
4. **Pod:** fit the motors, spools, front camera, inserts and O-ring. Feed each tendon through its bulkhead seat and channel to its spool, then push the pod into the front band against its shoulder. Fit the 8 front screws. The skin is now compressed by the 6 mm it was printed long.
5. Wind the tendons onto the spools and pre-tension them by about 0.3 mm. Zero the encoders and record a straight-pose baseline from both cameras.
6. Fit the front plate (O-ring, M3 screws with sealing washers), then the hub (O-ring), collar and key.

## Control

```python
from tools.continuum import motor_angles
motor_angles(theta_deg=20, phi_deg=90)   # spool degrees for the motors at 45, 135, 225, 315
```

This uses constant-curvature kinematics: L_i = (L0 − c) − θ·R_t·cos(φ − β_i). For follow-the-leader motion, each module copies the module ahead of it after the snake has advanced one pitch.

## Files

- `params.scad`: every dimension.
  - `tri_*`: the skin.
  - `r_seat`, `band_*`, `scr_*`, `or_*`: the new attachment.
- `lib.scad`: geometry.
  - The skin is one polyhedron built from a height field, in printed coordinates, and the bent preview passes every vertex through the arc map.
  - `print_parts.scad` and `assembly.scad` are the part selector and the preview (bend, direction, compression).
  - `export_all.sh` exports the parts. The skin mesh is large, so use `OSCAD_FLAGS="--backend=manifold"`.
- `tools/continuum.py`: stations, motor packing, insert clearances, skin numbers (`TriSkin`), stiffness against v0.4, loads.
- `tools/blindspots.py`, `tools/render_tri.py`, `tools/render_cutaway.py`: camera coverage, renders and the cutaway drawing.

The silicone skin and its moulds are not carried over. Use v0.4 if you want to go back to silicone.

**Not yet test-rendered in OpenSCAD** (there was no OpenSCAD in the build environment). The files pass static bracket and identifier checks. Values marked (*) in `params.scad` need checking against your motor and camera.
