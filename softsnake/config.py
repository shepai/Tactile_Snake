"""Configuration dataclasses for the modular tactile snake.

The defaults describe the physical v0.5 "continuum" module
(``physical robot/params.scad``):

* 180.5 mm module pitch. Rigid rear ring (female socket, rear camera,
  tendon anchors, skin seat), a 92 mm bending body, and a rigid pod (4 N20
  worm motors, front camera, skin seat, hollow screw coupling).
* No clamp nuts: each end of the skin is a band in a recessed seat, flush
  with a shoulder (r 40.4) and screwed down radially, so the skin is the
  outermost surface.
* 4 Dyneema tendons at azimuths 45/135/225/315 deg, radius 31.5 mm, wound
  on r 3.5 mm spools. One column of 4 OD 4 compression springs per tendon
  (about 1 N/mm, free length 27 mm), held at radius by 3 clear spacer rings.
* A printed TPU skin of 360 triangular tiles (24 columns, 12.3 mm side)
  joined by V folds, printed 6 mm long and mounted compressed. Every tile is
  a taxel with a 3 mm cone marker leaning 30 deg off the axis towards the
  rear camera.
* Two >=180 deg fisheye cameras per module: one in the rear ring looking
  along the body, one in the pod looking back.

Conventions
-----------
* The snake faces +x. The head is the root body (free joint); modules hang
  off it towards -x. Module frames sit at the module's front mating face.
* "z" in this file (and in geometry.py) is the hardware axial coordinate,
  measured from the rear mating face (socket bottom) towards the pod, so it
  matches the OpenSCAD files (shifted by ``sock_len``). ``pod_end`` decides
  whether the pod faces the head (default) or the tail.
* Azimuths: 0 deg = +y (the snake's left), 90 deg = +z (up).
* Units: metres, kilograms, seconds, radians unless a name ends in _deg.

Numbers marked (*) are estimates. Measure them on the real parts (the
``tpu_coupon`` test print, kitchen scale, motor datasheet) and update them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple


# --------------------------------------------------------------------------
# Skin materials
# --------------------------------------------------------------------------
# skin_bend   whole-body bending stiffness of the skin alone [Nm/rad]
# skin_axial  whole-body axial stiffness of the skin alone [N/m]   (*)
# tile_k      normal stiffness of one tile pressed in [N/m]          (*)
# tile_c      normal damping of one tile [N s/m]                     (*)
# membrane_k  coupling between edge-sharing tiles through a fold [N/m] (*)
# friction    sliding friction of the skin on the world              (*)
#
# Reference: the v0.4 skin you printed in 95A (16 columns, 0.5 mm folds).
# Its tendon-pull table (12 / 21.5 / 26 N at 10 / 20 / 25 deg, springs
# included) gives K_total 1.71 Nm/rad, of which 0.50 is the spring columns,
# leaving 1.21 Nm/rad for the skin. tools/continuum.py rates the v0.5 skin
# (24 columns, 1.6 mm tiles, 0.45 mm folds, 40 deg flanks) against that print:
#     95A ~2.5x   85A ~1.1x   70A ~0.5x
# and every skin number here is scaled by that factor. The absolute values
# are rough (+-50%): re-fit after the tpu_coupon / first-module tests.
V04_95A = dict(skin_bend=1.21, skin_axial=1500.0, tile_k=2500.0, membrane_k=50.0)


def _skin(rel: float, tile_c: float, friction: float) -> Dict[str, float]:
    d = {k: v * rel for k, v in V04_95A.items()}
    d.update(tile_c=tile_c, friction=friction, relative=rel)
    return d


MATERIALS: Dict[str, Dict[str, float]] = {
    "tpu95a": _skin(2.5, 4.0, 0.8),    # needs the 1:1000 N20s for the full range
    "tpu85a": _skin(1.1, 3.0, 0.9),    # recommended for v0.5
    "tpu70a": _skin(0.5, 2.0, 1.0),    # Filaflex 70A, direct-drive extruder
}


# --------------------------------------------------------------------------
@dataclass
class ActuationConfig:
    """Four tendons, each wound on a spool driven by an N20 worm gearmotor."""

    azimuths_deg: Tuple[float, ...] = (45.0, 135.0, 225.0, 315.0)
    radius: float = 0.0315             # tendon radius in the body (R_t)
    spool_radius: float = 0.0035       # sp_r
    # N20 1:300 worm gearmotor with encoder (1220WG-N20VA class)
    motor_rpm: float = 100.0           # (*) no-load spool speed at your supply voltage
    rated_torque: float = 0.0735       # 0.75 kg cm  -> 21 N of tendon pull
    stall_torque: float = 0.294        # 3.0 kg cm   -> 84 N
    speed_limit: bool = True           # slew spools at motor speed (False = ideal)
    load_slows_motor: bool = True      # linear torque-speed curve when reeling in
    # The tendon (Dyneema + spool + worm) is modelled as a stiff one-sided
    # spring that can only pull.
    cable_stiffness: float = 30000.0   # [N/m] (*) Dyneema 0.8 mm over ~0.1 m + spool
    cable_damping: float = 30.0        # [N s/m]
    pretension: Optional[float] = None  # [N] at rest; None = spring preload per column
    # command limits (v0.5 skin): ~24 deg in any direction at full length,
    # ~30 deg once the body is 5 mm shorter
    max_bend_deg: float = 24.0
    max_bend_shortened_deg: float = 30.0
    shortening_for_max_bend: float = 0.005
    max_compression: float = 0.010     # how far the body can be pulled shorter [m] (*)

    @property
    def rated_pull(self) -> float:
        return self.rated_torque / self.spool_radius

    @property
    def stall_pull(self) -> float:
        return self.stall_torque / self.spool_radius


@dataclass
class SpringConfig:
    """Compression springs around each tendon, one per gap between rings.

    Preload comes from the free length and the installed length (gap plus
    the spring seats: 2 mm deep in the end rings, 0.8 mm each side of a
    spacer), unless ``preload`` is set.
    """

    stiffness: float = 1000.0          # [N/m] per spring (about 1 N/mm) (*)
    free_length: float = 0.027         # BOM: free length >= 27 mm
    seat_end: float = 0.002            # seat_end in params.scad
    seat_mid: float = 0.0008           # seat_mid
    preload: Optional[float] = None    # [m] override (same for every gap)
    damping: float = 0.5               # [N s/m]
    outer_diameter: float = 0.004      # OD 4 (OD 6 hides 1 marker in 5)


@dataclass
class BodyConfig:
    """The 92 mm bending part between the rear ring and the pod.

    It is simulated as rigid stations (the spacer rings) joined by a 3-DoF
    joint in the middle of each gap: bend about z (pan), bend about y
    (tilt) and an axial slide (compression). Bending and compression come
    only from the tendons; the springs and skin set the stiffness.
    """

    length: float = 0.092              # body_len (mounted)
    n_spacers: int = 3
    spacer_thickness: float = 0.003
    spacer_inner_radius: float = 0.0275
    spacer_outer_radius: float = 0.0355
    spacer_mass: float = 0.008         # acrylic ring + share of the springs
    skin_bend_stiffness: Optional[float] = None   # None = from the material
    skin_axial_stiffness: Optional[float] = None
    bend_damping: float = 0.02         # per gap joint [N m s/rad]
    axial_damping: float = 2.0         # per gap joint [N s/m]
    # Extra joint inertia keeps the light spacer stations stable at 1 ms.
    # Bending and compression are motor-speed limited, so the effect on the
    # motion is negligible.
    bend_armature: float = 4e-4        # [kg m^2]
    axial_armature: float = 0.15       # [kg]
    joint_range_margin: float = 1.15   # hard stop = this x the command limit

    @property
    def n_gaps(self) -> int:
        return self.n_spacers + 1

    @property
    def gap(self) -> float:
        return (self.length - self.n_spacers * self.spacer_thickness) / self.n_gaps


@dataclass
class SkinConfig:
    """Printed TPU triangle-tile skin (v0.5). Each tile is one simulated node.

    The lattice is laid out on the printed length (body + ``printed_extra``)
    and scaled onto the mounted body, as in lib.scad. The tile set matches
    ``tri_tiles``: every centroid more than S/4 from the ends (360 tiles).

    A node has a slide joint along the outward normal (the tile pressing
    in), optionally two tangential slides (shear), a contact sphere whose
    outer pole sits at the fold ridges, and a marker at the tip of its cone.
    Edge-sharing tiles are tied by spring tendons (the folds).
    """

    columns: int = 24                  # tri_nu (multiple of 8)
    lattice_radius_: float = 0.0406    # tri_rlat: sets the tile side with columns
    printed_extra: float = 0.006       # tri_pre: printed this much longer, mounted compressed
    inner_radius: float = 0.0388       # r_seat + tri_gap: tile inner face at the ends
    bulge: float = 0.003               # inner face grows this much at mid-body
    tile_thickness: float = 0.0016     # tri_t
    outer_offset: float = 0.0020       # inner face -> fold ridge (tri_h 1.54 + 0.45 wall)
    contact_radius: float = 0.004      # contact sphere per tile (inscribed radius 3.5 mm)
    node_mass: float = 0.00014         # tile + share of the folds [kg] (*)
    node_armature: float = 0.003       # extra slide inertia; raised automatically for
                                       # stiff tiles so the 1 ms step stays stable
    normal_stiffness: Optional[float] = None    # None = from the material
    normal_damping: Optional[float] = None
    membrane_stiffness: Optional[float] = None
    membrane_damping: float = 0.05
    shear: bool = False                # add 2 tangential DoFs per tile
    shear_stiffness: float = 3000.0    # (*)
    shear_damping: float = 2.0
    max_indent: float = 0.004          # tile stops on the spring columns
    max_bulge: float = 0.001
    max_shear: float = 0.002
    friction: Optional[Tuple[float, float, float]] = None   # None = material
    solref: Tuple[float, float] = (0.005, 1.0)
    rgba: Tuple[float, float, float, float] = (0.16, 0.16, 0.17, 1.0)   # black TPU
    marker_length: float = 0.0033      # cone height (mk_len + 0.3 embedded)
    marker_base_offset: float = 0.0003  # cone base sits 0.3 mm into the tile
    marker_tilt_deg: float = 60.0      # from the inward normal: 30 deg off the axis
    marker_radius: float = 0.0008
    marker_rgba: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    @property
    def lattice_radius(self) -> float:
        return self.lattice_radius_

    @property
    def tile_side(self) -> float:
        """Lattice triangle side (tri_S), 12.3 mm at 24 columns."""
        import math
        du = 2 * math.pi * self.lattice_radius_ / self.columns
        return du * 2 / math.sqrt(3)


@dataclass
class TactileCameraConfig:
    """Two fisheye cameras per module looking at the inside of the skin.

    ``ring``: in the rear ring, looking along the body towards the pod.
    ``pod``:  in the pod between the motors, looking back at the ring.
    """

    ring_offset: float = 0.0025        # lens tip relative to the body start [m] (*)
    pod_offset: float = 0.0            # lens tip relative to the body end (flush)
    fisheye_fov_deg: float = 180.0     # use a >=180 deg lens
    width: int = 240
    height: int = 240
    projection: str = "fisheye"        # synthetic marker image: "fisheye" | "pinhole"
    fovy_deg: float = 150.0            # MuJoCo render (pinhole only, < 180)
    dot_radius_px: float = 2.0


@dataclass
class ModuleConfig:
    """One module. Axial lengths follow params.scad / lib.scad (v0.5)."""

    socket_len: float = 0.0105         # rear socket the neighbour's collar screws into
    ring_len: float = 0.016            # socket bottom -> body start (shoulder + seat)
    pod_len: float = 0.051             # body end -> front plate face (seat, motor bay, plate)
    coupling_len: float = 0.0215       # front plate face -> hub flange (mating) face
    pod_end: str = "front"             # "front": pod faces the head; "rear": the tail
    # rigid exterior (everything stays at or below the skin)
    shoulder_len: float = 0.002
    band_len: float = 0.014            # skin band / seat length
    shoulder_radius: float = 0.0404    # r_seat + band_t: flush with the skin bands
    front_plate_len: float = 0.006     # fp_t
    socket_radius: float = 0.027
    hub_radius: float = 0.0175         # hub base
    collar_radius: float = 0.025       # knurled collar grip
    collar_grip_len: float = 0.0055
    # masses (*) weigh your parts
    ring_mass: float = 0.050           # rear ring + camera + LEDs + inserts
    pod_mass: float = 0.140            # pod + 4 motors + spools + camera + board + coupling
    rigid_friction: Tuple[float, float, float] = (0.4, 0.005, 0.0001)   # PETG
    material: str = "tpu85a"
    body: BodyConfig = field(default_factory=BodyConfig)
    actuation: ActuationConfig = field(default_factory=ActuationConfig)
    springs: SpringConfig = field(default_factory=SpringConfig)
    skin: SkinConfig = field(default_factory=SkinConfig)
    camera: TactileCameraConfig = field(default_factory=TactileCameraConfig)

    @property
    def pitch(self) -> float:
        """Distance between the mating faces of consecutive modules."""
        return self.ring_len + self.body.length + self.pod_len + self.coupling_len

    @property
    def mat(self) -> Dict[str, float]:
        try:
            return MATERIALS[self.material]
        except KeyError:
            raise ValueError(f"unknown material {self.material!r}; options {sorted(MATERIALS)}")

    # resolved material-dependent values -----------------------------------
    @property
    def skin_bend_stiffness(self) -> float:
        b = self.body.skin_bend_stiffness
        return self.mat["skin_bend"] if b is None else b

    @property
    def skin_axial_stiffness(self) -> float:
        b = self.body.skin_axial_stiffness
        return self.mat["skin_axial"] if b is None else b

    @property
    def tile_stiffness(self) -> float:
        s = self.skin.normal_stiffness
        return self.mat["tile_k"] if s is None else s

    @property
    def tile_damping(self) -> float:
        s = self.skin.normal_damping
        return self.mat["tile_c"] if s is None else s

    @property
    def membrane_stiffness(self) -> float:
        s = self.skin.membrane_stiffness
        return self.mat["membrane_k"] if s is None else s

    @property
    def skin_friction(self) -> Tuple[float, float, float]:
        f = self.skin.friction
        return (self.mat["friction"], 0.01, 0.001) if f is None else f

    def spring_preloads(self):
        """Spring compression at the straight pose, per gap (rear to front) [m]."""
        b, sp = self.body, self.springs
        n = b.n_gaps
        if sp.preload is not None:
            return [sp.preload] * n
        out = []
        for g in range(n):
            seats = (sp.seat_end if g == 0 else sp.seat_mid) + \
                    (sp.seat_end if g == n - 1 else sp.seat_mid)
            out.append(max(0.0, sp.free_length - (b.gap + seats)))
        return out

    @property
    def skin_preload_force(self) -> float:
        """Axial push of the skin, printed long and mounted compressed [N]."""
        return self.skin_axial_stiffness * self.skin.printed_extra

    @property
    def pretension(self) -> float:
        """Tendon tension at the straight rest pose [N]: the cables hold the
        mean axial push of the springs and the compressed skin."""
        p = self.actuation.pretension
        if p is not None:
            return p
        n_t = len(self.actuation.azimuths_deg)
        spring = self.springs.stiffness * sum(self.spring_preloads()) / self.body.n_gaps
        return spring + self.skin_preload_force / n_t


@dataclass
class SnakeConfig:
    n_modules: int = 6
    module: ModuleConfig = field(default_factory=ModuleConfig)
    # Indices of modules that get the tactile skin. None = all of them.
    # Others get a plain collision envelope (much cheaper to simulate).
    sensorised: Optional[Sequence[int]] = None
    head_size: Tuple[float, float, float] = (0.05, 0.042, 0.04)   # nose ellipsoid semi-axes
    head_mass: float = 0.12
    tail_length: float = 0.12
    timestep: float = 0.001
    integrator: str = "implicitfast"
    spawn_height: Optional[float] = None   # default: outer radius + 3 mm

    def is_sensorised(self, i: int) -> bool:
        return self.sensorised is None or i in self.sensorised


@dataclass
class SceneConfig:
    # "flat" | "pegs" | "rubble" | "texture", or a procedural terrain from
    # terrain.py: "surfaces" | "rough" | "slope" | "stairs" | "pipe_field" |
    # "pipe" | "course", or segments joined with "+" (e.g. "rough+stairs+pipe")
    terrain: str = "flat"
    difficulty: float = 0.5      # procedural terrains: 0 (easy) .. 1 (hard)
    terrain_width: float = 1.4   # procedural terrains: width of the route [m]
    show_goal: bool = True       # draw the goal of a procedural terrain
    floor_friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)
    extent: float = 3.0          # half-width of the area obstacles are placed in
    peg_spacing: float = 0.30
    peg_radius: float = 0.015
    peg_height: float = 0.15
    n_rubble: int = 60
    texture_spacing: float = 0.035
    texture_bump_radius: float = 0.006
    texture_extent: Tuple[float, float] = (1.6, 0.6)   # half-sizes x, y
    indenter: bool = True        # mocap sphere for press tests / calibration
    indenter_radius: float = 0.015
    seed: int = 0
