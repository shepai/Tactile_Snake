"""Configuration dataclasses for the modular soft tactile snake.

Conventions
-----------
* The snake faces +x. The head is the root body (free joint); modules hang
  off it in a chain towards -x, and the tail is attached to the last module.
* Every module's body frame sits at its *front* connector, which is also
  where its three servo joints are. So module i's joints rotate module i
  (and everything behind it) relative to module i-1 (or the head).
* Units: metres, kilograms, seconds, radians (camera fovy is degrees, as
  MuJoCo requires).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


@dataclass
class JointConfig:
    """One servo axis of the pan/tilt/roll box."""

    name: str
    axis: Tuple[float, float, float]
    range_deg: float
    kp: float = 20.0            # position-servo gain [Nm/rad]
    force_limit: float = 4.0    # servo torque limit [Nm]
    damping: float = 0.15       # joint viscous damping [Nm s/rad]
    armature: float = 0.005     # reflected rotor inertia [kg m^2]


def default_joints() -> List[JointConfig]:
    # pan  = lateral bend about z (yaw of the segment)
    # tilt = vertical bend about y (pitch)
    # roll = twist about the snake's long axis x
    # Rename / re-axis these freely; gaits address joints by name.
    return [
        JointConfig("pan", (0.0, 0.0, 1.0), 60.0),
        JointConfig("tilt", (0.0, 1.0, 0.0), 45.0),
        JointConfig("roll", (1.0, 0.0, 0.0), 90.0, kp=10.0, force_limit=2.0),
    ]


@dataclass
class SkinConfig:
    """Soft exterior of a module, modelled TacTip-style as a lattice of
    elastic nodes.

    Each node is a small body on the bulb surface with a radial slide joint
    (the gel's compressive stiffness) and, optionally, two tangential slide
    joints (shear). Neighbouring nodes are tied together by spring tendons
    (the skin membrane), so a press spreads realistically. Each node carries
    one marker on its inner side, which the internal camera sees.
    """

    rings: int = 7                     # marker rings along the bulb
    nodes_per_ring: int = 16           # markers around each ring
    hex_offset: bool = True            # stagger alternate rings (TacTip-like)
    theta_min: float = 0.5             # polar cut-off at the bulb ends [rad]
    node_radius: float = 0.010         # contact sphere radius [m]
    node_mass: float = 0.002           # [kg]
    shear: bool = False                # add 2 tangential DoFs per node
    normal_stiffness: float = 150.0    # [N/m] per node (gel)
    normal_damping: float = 0.8        # [N s/m]
    shear_stiffness: float = 80.0
    shear_damping: float = 0.5
    max_indent: float = 0.014          # how far a node can be pushed in [m]
    max_bulge: float = 0.003           # how far it can bulge out [m]
    max_shear: float = 0.004
    node_armature: float = 0.002       # adds effective mass -> more stable
    membrane_stiffness: float = 60.0   # tendon spring between neighbours [N/m]
    membrane_damping: float = 0.05
    friction: Tuple[float, float, float] = (0.9, 0.01, 0.001)
    solref: Tuple[float, float] = (0.005, 1.0)
    rgba: Tuple[float, float, float, float] = (0.93, 0.74, 0.64, 1.0)
    marker_radius: float = 0.0016
    marker_depth: float = 0.6          # marker offset inward, x node_radius
    marker_rgba: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)


@dataclass
class TactileCameraConfig:
    """Camera inside each module, at the rear of the bulb, looking forward
    (+x) at the inside of the skin."""

    inset: float = 0.15           # distance from rear bulb cap, x bulb half-length
    fovy_deg: float = 110.0       # for MuJoCo rendering (pinhole only)
    width: int = 160
    height: int = 120
    projection: str = "fisheye"   # synthetic marker image: "fisheye" | "pinhole"
    fisheye_fov_deg: float = 110.0   # markers span ~0-50 deg off-axis at rest
    dot_radius_px: float = 2.0


@dataclass
class ModuleConfig:
    bulb_half_length: float = 0.06     # a: semi-axis along the snake
    bulb_radius: float = 0.045         # R: semi-axis across
    neck_length: float = 0.022         # full connector length between bulbs
    neck_radius: float = 0.020
    flange_radius: float = 0.025       # connector ring
    core_mass: float = 0.18            # servos + connector + camera [kg]
    rigid_shell_mass: float = 0.15     # used when the module has no soft skin
    joints: List[JointConfig] = field(default_factory=default_joints)
    skin: SkinConfig = field(default_factory=SkinConfig)
    camera: TactileCameraConfig = field(default_factory=TactileCameraConfig)

    @property
    def pitch(self) -> float:
        """Distance between consecutive module joints."""
        return 2.0 * self.bulb_half_length + self.neck_length

    @property
    def bulb_center_x(self) -> float:
        """Bulb centre in the module frame."""
        return -0.5 * self.neck_length - self.bulb_half_length


@dataclass
class SnakeConfig:
    n_modules: int = 6
    module: ModuleConfig = field(default_factory=ModuleConfig)
    # Indices of modules that get the soft tactile skin. None = all of them.
    # Others get a rigid shell (much cheaper to simulate).
    sensorised: Optional[Sequence[int]] = None
    head_size: Tuple[float, float, float] = (0.05, 0.04, 0.036)
    head_mass: float = 0.12
    tail_length: float = 0.09
    timestep: float = 0.002
    integrator: str = "implicitfast"
    spawn_height: Optional[float] = None   # default: bulb radius + 5 mm

    def is_sensorised(self, i: int) -> bool:
        return self.sensorised is None or i in self.sensorised


@dataclass
class SceneConfig:
    terrain: str = "flat"        # "flat" | "pegs" | "rubble" | "texture"
    floor_friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)
    extent: float = 3.0          # half-width of the area obstacles are placed in
    peg_spacing: float = 0.22
    peg_radius: float = 0.015
    peg_height: float = 0.12
    n_rubble: int = 60
    texture_spacing: float = 0.035
    texture_bump_radius: float = 0.006
    texture_extent: Tuple[float, float] = (1.6, 0.6)   # half-sizes x, y
    indenter: bool = True        # mocap sphere for press tests / calibration
    indenter_radius: float = 0.015
    seed: int = 0
