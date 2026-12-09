"""Procedural MJCF generator for the tendon-driven tactile snake (v0.5 modules).

`build_mjcf(cfg, scene)` returns the XML string and a `SnakeLayout` that
records every name the simulator needs (joints, tendons, motors, skin tiles,
markers, cameras), so nothing downstream has to parse names.

Each module is a chain of rigid stations (sim order, front to back):

    pod  ->  spacer3  ->  spacer2  ->  spacer1  ->  rear ring      (pod_end="front")

joined by a 3-DoF joint (pan, tilt, comp) in the middle of each spring gap.
Four spatial tendons run from the pod through every spacer to the rear ring
and are pulled by position-controlled motors that can only pull. A
compression spring per tendon per gap is a passive spatial tendon. The 360
TPU tiles ride on the station under them and press in along their normals.
Modules are screwed together, so the last station of one module is the
rigid parent of the next module's first station.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import ModuleConfig, SceneConfig, SnakeConfig
from .geometry import XYAXES, ModuleGeometry, membrane_joint_stiffness
from .kinematics import TendonKinematics
from .terrain import COLOURS, SEGMENTS, TERRAINS, Terrain, build_terrain

# Collision bits: robot geoms (contype 2, conaffinity 1) never collide with
# each other but do collide with the world (contype 1, conaffinity 1).
ROBOT_COL = {"contype": "2", "conaffinity": "1"}
WORLD_COL = {"contype": "1", "conaffinity": "1"}
NO_COL = {"contype": "0", "conaffinity": "0"}

# Geom groups (MuJoCo viewer toggles 0-5)
G_WORLD, G_SKIN, G_CORE, G_TENDON, G_MARKER, G_SITE = 0, 1, 2, 3, 4, 5

LOOK_FORWARD = XYAXES[+1]    # kept for backwards compatibility


def _f(v) -> str:
    if np.isscalar(v):
        return f"{float(v):.6g}"
    return " ".join(f"{float(x):.6g}" for x in v)


# --------------------------------------------------------------------------
# Layout records
# --------------------------------------------------------------------------
@dataclass
class SkinLayout:
    module_index: int
    module_body: str
    cameras: Dict[str, str]          # "ring" / "pod" -> MJCF camera name
    camera_pos: Dict[str, np.ndarray]   # rest position, module frame
    camera_look: Dict[str, int]      # +1 looks along +x of the module frame
    node_bodies: List[str]
    node_geoms: List[str]
    node_joints: List[List[str]]     # per tile: [normal, (shear1, shear2)]
    dof_axes: np.ndarray             # (n, n_dof, 3) in the module frame (rest)
    marker_geoms: List[str]
    rest_pos: np.ndarray             # contact sphere centres, module frame (n, 3)
    marker_rest_pos: np.ndarray      # cone tips, module frame (n, 3)
    normals: np.ndarray              # outward normals (n, 3)
    ring: np.ndarray                 # row index along the body (rear = 0)
    phi: np.ndarray                  # azimuth [rad]
    column: np.ndarray
    bz: np.ndarray                   # position along the body [m]
    station: np.ndarray              # sim-order station index
    tendons: List[str] = field(default_factory=list)   # membrane (fold) springs

    @property
    def n_nodes(self) -> int:
        return len(self.node_bodies)

    @property
    def camera(self) -> str:         # backwards compatibility
        return self.cameras["ring"]


@dataclass
class ModuleLayout:
    index: int
    body: str                        # module body = first station (front)
    stations: List[str]              # sim order
    station_frame_x: np.ndarray      # station frame origins, module frame
    joints: List[List[str]]          # per gap (sim order): [pan, tilt, comp]
    tendons: List[str]               # 4 actuated tendons
    actuators: List[str]             # 4 motors
    springs: List[str]
    imu_site: str
    cameras: Dict[str, str]
    skin: Optional[SkinLayout]

    @property
    def camera(self) -> str:
        return self.cameras["ring"]


@dataclass
class SnakeLayout:
    head_body: str
    head_camera: str
    head_site: str
    root_joint: str
    modules: List[ModuleLayout]
    indenter_body: Optional[str]
    tendon_azimuths_deg: Tuple[float, ...] = ()
    terrain: Optional[Terrain] = None     # procedural terrains: route, goal, geoms


# --------------------------------------------------------------------------
# MJCF helpers
# --------------------------------------------------------------------------
def _sub(parent, tag, attrs=None, **kw):
    a = dict(attrs or {})
    a.update({k: str(v) for k, v in kw.items()})
    return ET.SubElement(parent, tag, a)


def _header(root, cfg: SnakeConfig):
    mod = cfg.module
    cam = mod.camera
    _sub(root, "compiler", angle="radian", autolimits="true")
    _sub(root, "option", timestep=_f(cfg.timestep), integrator=cfg.integrator)
    vis = _sub(root, "visual")
    _sub(vis, "global", offwidth=max(640, cam.width), offheight=max(480, cam.height))
    _sub(vis, "quality", shadowsize="4096")
    _sub(vis, "map", znear="0.002", zfar="60")
    _sub(vis, "headlight", ambient=".4 .4 .4", diffuse=".5 .5 .5", specular=".1 .1 .1")

    asset = _sub(root, "asset")
    _sub(asset, "texture", name="sky", type="skybox", builtin="gradient",
         rgb1=".35 .5 .65", rgb2="0 0 0", width="512", height="3072")
    _sub(asset, "texture", name="grid", type="2d", builtin="checker",
         rgb1=".18 .22 .26", rgb2=".12 .15 .18", width="512", height="512",
         mark="edge", markrgb=".5 .55 .6")
    _sub(asset, "material", name="grid", texture="grid", texrepeat="10 10",
         reflectance=".08")
    _sub(asset, "material", name="metal", rgba=".55 .57 .6 1", specular=".6",
         shininess=".6")
    _sub(asset, "material", name="petg", rgba=".85 .62 .2 1", specular=".3")
    _sub(asset, "material", name="dark", rgba=".12 .12 .13 1")
    _sub(asset, "material", name="acrylic", rgba=".75 .9 1 .35")

    sk = mod.skin
    d = _sub(root, "default")
    d_skin = _sub(d, "default", {"class": "skin"})
    _sub(d_skin, "geom", ROBOT_COL, type="sphere", condim="3", group=G_SKIN,
         friction=_f(mod.skin_friction), solref=_f(sk.solref), solimp=".9 .95 .001",
         rgba=_f(sk.rgba))
    d_mark = _sub(d, "default", {"class": "marker"})
    _sub(d_mark, "geom", NO_COL, type="sphere", group=G_MARKER,
         size=_f(sk.marker_radius), rgba=_f(sk.marker_rgba), mass="0")
    d_core = _sub(d, "default", {"class": "core"})
    _sub(d_core, "geom", NO_COL, group=G_CORE, material="dark")
    d_rigid = _sub(d, "default", {"class": "rigid"})
    _sub(d_rigid, "geom", ROBOT_COL, condim="3", group=G_SKIN,
         friction=_f(mod.rigid_friction), solref=_f(sk.solref), material="petg")
    d_band = _sub(d, "default", {"class": "band"})       # skin bands: TPU on the seats
    _sub(d_band, "geom", ROBOT_COL, condim="3", group=G_SKIN, friction=_f(mod.skin_friction),
         solref=_f(sk.solref), rgba=_f(sk.rgba))
    d_deco = _sub(d, "default", {"class": "deco"})
    _sub(d_deco, "geom", NO_COL, group=G_SKIN, mass="0.0001")


def is_procedural(name: str) -> bool:
    return name != "flat" and (name in TERRAINS or "+" in name or name in SEGMENTS)


def _procedural(root, wb, scene: SceneConfig, cfg: SnakeConfig) -> Terrain:
    mod = cfg.module
    r_s = max(mod.shoulder_radius, float(ModuleGeometry(mod).r_outer(mod.body.length / 2)))
    behind = cfg.n_modules * mod.pitch + cfg.tail_length + 0.3
    T = build_terrain(scene.terrain, scene.difficulty, scene.seed, snake_radius=r_s,
                      width=scene.terrain_width, behind=behind)
    asset = root.find("asset")
    for k, h in enumerate(T.hfields):
        nr, nc = h.data.shape
        _sub(asset, "hfield", name=f"hf{k}", nrow=nr, ncol=nc,
             size=_f((h.half_x, h.half_y, h.height, h.base)),
             elevation=" ".join(f"{v:.4f}" for v in h.data.ravel()))
        _sub(wb, "geom", WORLD_COL, name=f"hfield{k}", type="hfield", hfield=f"hf{k}",
             pos=_f(h.pos), rgba=COLOURS["concrete"], friction=_f(scene.floor_friction),
             group=G_WORLD)
    for k, p in enumerate(T.prims):
        fr = scene.floor_friction if p.friction is None else (p.friction, 0.005, 0.0001)
        _sub(wb, "geom", WORLD_COL if p.collide else NO_COL, name=f"{p.tag or p.kind}{k}",
             type=p.kind, pos=_f(p.pos), size=_f(p.size), quat=_f(p.quat),
             rgba=COLOURS[p.colour], friction=_f(fr), group=G_WORLD)
    if scene.show_goal:
        _sub(wb, "geom", NO_COL, name="goal", type="cylinder",
             pos=_f(T.goal + [0, 0, 0.002]), size=_f((T.goal_radius, 0.002)),
             rgba=COLOURS["goal"], group=G_WORLD)
    return T


def _scene(root, wb, scene: SceneConfig, cfg: SnakeConfig, snake_x_min: float):
    _sub(wb, "light", name="sun", pos="0 0 5", dir="0 0 -1", cutoff="60",
         diffuse=".7 .7 .7", castshadow="true")
    _sub(wb, "geom", WORLD_COL, name="floor", type="plane", size="0 0 .05",
         material="grid", friction=_f(scene.floor_friction), group=G_WORLD)
    rng = np.random.default_rng(scene.seed)
    clear_r = cfg.module.shoulder_radius + 0.06

    def clear(x, y):  # keep the spawn line free
        return not (snake_x_min - 0.05 < x < 0.15 and abs(y) < clear_r)

    E = scene.extent
    if scene.terrain == "pegs":
        s = scene.peg_spacing
        n = int(E / s)
        c = 0
        for ix in range(-n, n + 1):
            for iy in range(-n, n + 1):
                x = ix * s + (0.5 * s if iy % 2 else 0.0)
                y = iy * s * math.sqrt(3) / 2
                if not clear(x, y):
                    continue
                _sub(wb, "geom", WORLD_COL, name=f"peg{c}", type="cylinder",
                     pos=_f((x, y, scene.peg_height / 2)),
                     size=_f((scene.peg_radius, scene.peg_height / 2)),
                     material="metal", group=G_WORLD)
                c += 1
    elif scene.terrain == "rubble":
        c = 0
        while c < scene.n_rubble:
            x, y = rng.uniform(-E, E, 2)
            if not clear(x, y):
                continue
            hs = rng.uniform(0.008, 0.03, 3)
            yaw = rng.uniform(0, math.pi)
            _sub(wb, "geom", WORLD_COL, name=f"rock{c}", type="box",
                 pos=_f((x, y, hs[2])), size=_f(hs),
                 quat=_f((math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))),
                 rgba=".45 .42 .38 1", group=G_WORLD)
            c += 1
    elif scene.terrain == "texture":
        s, r = scene.texture_spacing, scene.texture_bump_radius
        hx, hy = scene.texture_extent
        c = 0
        for x in np.arange(-hx, hx + 1e-9, s):
            for y in np.arange(-hy, hy + 1e-9, s):
                _sub(wb, "geom", WORLD_COL, name=f"bump{c}", type="sphere",
                     pos=_f((x, y, 0.0)), size=_f(r), rgba=".6 .6 .62 1",
                     group=G_WORLD)
                c += 1
    elif is_procedural(scene.terrain):
        return _procedural(root, wb, scene, cfg)
    elif scene.terrain != "flat":
        raise ValueError(f"unknown terrain {scene.terrain!r}; built-in: flat, pegs, rubble, "
                         f"texture; procedural: {sorted(TERRAINS)} or segments "
                         f"{sorted(SEGMENTS)} joined with '+'")
    return None


# --------------------------------------------------------------------------
class _ModuleTemplate:
    """Everything that is identical for every module, computed once."""

    def __init__(self, mod: ModuleConfig):
        self.mod = mod
        self.geo = ModuleGeometry(mod)
        self.kin = TendonKinematics(mod)
        self.stations = self.geo.stations()
        self.frame_x = np.array([s.frame_x for s in self.stations])
        self.hinge_x = self.frame_x[1:]
        self.sites = self.geo.tendon_sites()
        self.tiles = self.geo.tiles()
        self.pairs = self.geo.tile_neighbours(self.tiles)
        self.cams = self.geo.cameras()
        b = mod.body
        n = b.n_gaps
        mem = membrane_joint_stiffness(self.pairs, self.tiles.node, self.tiles.station,
                                       self.hinge_x, mod.membrane_stiffness)
        kb = n * mod.skin_bend_stiffness
        ka = n * mod.skin_axial_stiffness
        # Take the fold springs' share off the joints so the whole body keeps
        # the calibrated stiffness (floor at 20% of the skin value).
        self.k_pan = np.maximum(kb - mem[:, 0], 0.2 * kb)
        self.k_tilt = np.maximum(kb - mem[:, 1], 0.2 * kb)
        self.k_comp = np.maximum(ka - mem[:, 2], 0.2 * ka)
        self.k_rigid = (kb, ka)    # used when the module has no skin
        self.bend_range = b.joint_range_margin * self.kin.theta_hi / n
        self.comp_range = b.joint_range_margin * self.kin.c_max / n
        # The skin is printed long and mounted compressed: its joint springs
        # rest at an extended position, so it pushes the rings apart.
        self.comp_springref = -mod.skin.printed_extra / n
        # spring preload per gap, in sim (front-to-back) order
        pre = mod.spring_preloads()                    # rear to front
        self.spring_preload_sim = pre[::-1] if self.geo.a > 0 else list(pre)


def _add_module(parent, i: int, cfg: SnakeConfig, T: _ModuleTemplate, pos_x: float,
                is_last: bool):
    mod, geo, kin = cfg.module, T.geo, T.kin
    sk, b, act, sp = mod.skin, mod.body, mod.actuation, mod.springs
    sensorised = cfg.is_sensorised(i)

    bodies, station_names, joints = [], [], []
    p = parent
    for j, s in enumerate(T.stations):
        pos = pos_x if j == 0 else s.frame_x - T.stations[j - 1].frame_x
        bn = f"m{i}_{s.name}"
        bd = _sub(p, "body", name=bn, pos=_f((pos, 0, 0)))
        if j > 0:
            g = j - 1
            k_pan, k_tilt, k_comp = ((T.k_pan[g], T.k_tilt[g], T.k_comp[g]) if sensorised
                                     else (T.k_rigid[0], T.k_rigid[0], T.k_rigid[1]))
            names = [f"m{i}_g{g}_pan", f"m{i}_g{g}_tilt", f"m{i}_g{g}_comp"]
            _sub(bd, "joint", name=names[0], type="hinge", pos="0 0 0", axis="0 0 1",
                 range=_f((-T.bend_range, T.bend_range)), stiffness=_f(k_pan),
                 damping=_f(b.bend_damping), armature=_f(b.bend_armature))
            _sub(bd, "joint", name=names[1], type="hinge", pos="0 0 0", axis="0 1 0",
                 range=_f((-T.bend_range, T.bend_range)), stiffness=_f(k_tilt),
                 damping=_f(b.bend_damping), armature=_f(b.bend_armature))
            # slide along +x moves this station towards the one in front:
            # positive = compression
            _sub(bd, "joint", name=names[2], type="slide", pos="0 0 0", axis="1 0 0",
                 range=_f((-0.003, T.comp_range)), stiffness=_f(k_comp),
                 springref=_f(T.comp_springref),
                 damping=_f(b.axial_damping), armature=_f(b.axial_armature))
            joints.append(names)
        bodies.append(bd)
        station_names.append(bn)
        p = bd

    def local(j, x):
        return x - T.frame_x[j]

    sidx = {s.kind: j for j, s in enumerate(T.stations) if s.kind != "spacer"}
    # --- rigid parts -----------------------------------------------------------
    for name, kind, z0, z1, r, frac, mat in geo.rigid_parts():
        j = sidx[kind]
        m = frac * (mod.ring_mass if kind == "ring" else mod.pod_mass)
        x0, x1 = local(j, float(geo.X(z0))), local(j, float(geo.X(z1)))
        _sub(bodies[j], "geom", {"class": "band" if mat == "tpu" else "rigid"},
             name=f"m{i}_{name}", type="cylinder", fromto=_f((x0, 0, 0, x1, 0, 0)),
             size=_f(r), mass=_f(m))
    j = sidx["pod"]
    for k, (zc, az) in enumerate(geo.motor_boxes()):
        a = math.radians(az)
        y, z = 0.026 * math.cos(a), 0.026 * math.sin(a)
        _sub(bodies[j], "geom", {"class": "core"}, name=f"m{i}_motor{k}", type="box",
             pos=_f((local(j, float(geo.X(zc))), y, z)), size="0.006 0.005 0.005",
             euler=_f((a, 0, 0)), mass="0.0001", material="metal")
    # spacer rings (clear acrylic, visual only)
    for j, s in enumerate(T.stations):
        if s.kind != "spacer":
            continue
        xc = local(j, float(geo.X(s.site_z)))
        h = 0.5 * b.spacer_thickness
        _sub(bodies[j], "geom", {"class": "deco"}, name=f"m{i}_{s.name}_disc",
             type="cylinder", fromto=_f((xc - h, 0, 0, xc + h, 0, 0)),
             size=_f(b.spacer_outer_radius), mass=_f(b.spacer_mass), material="acrylic")
    # tendon sites
    site_names = []
    for j in range(len(T.stations)):
        row = []
        for k in range(len(act.azimuths_deg)):
            sn = f"m{i}_{T.stations[j].name}_t{k}"
            x, y, z = T.sites[j, k]
            _sub(bodies[j], "site", name=sn, pos=_f((local(j, x), y, z)), size="0.0012",
                 group=G_SITE)
            row.append(sn)
        site_names.append(row)
    # cameras
    cam_names, cam_pos, cam_look = {}, {}, {}
    for cname, (cpos, look, j) in T.cams.items():
        cn = f"m{i}_cam_{cname}"
        xl = local(j, cpos[0])
        _sub(bodies[j], "geom", {"class": "core"}, name=f"{cn}_housing", type="cylinder",
             fromto=_f((xl - look * 0.012, 0, 0, xl - look * 0.002, 0, 0)), size="0.008",
             mass="0.0001")
        _sub(bodies[j], "camera", name=cn, pos=_f((xl, 0, 0)), xyaxes=XYAXES[look],
             fovy=_f(mod.camera.fovy_deg))
        cam_names[cname], cam_pos[cname], cam_look[cname] = cn, cpos.copy(), look
    j = sidx["pod"]
    imu = f"m{i}_imu"
    _sub(bodies[j], "site", name=imu,
         pos=_f((local(j, float(geo.X(geo.z_body1 + 0.5 * mod.pod_len))), 0, 0)),
         size="0.005", group=G_SITE)

    if is_last:  # tail cap screwed into the last station
        j = len(T.stations) - 1
        L = cfg.tail_length
        x0 = local(j, -mod.pitch)
        for s_, (u0, u1, rr) in enumerate([(0.0, 0.35, 1.0), (0.35, 0.7, 0.7), (0.7, 1.0, 0.35)]):
            _sub(bodies[j], "geom", {"class": "rigid"}, name=f"tail{s_}", type="capsule",
                 fromto=_f((x0 - u0 * L, 0, 0.1 * u0 * L, x0 - u1 * L, 0, 0.1 * u1 * L)),
                 size=_f(rr * mod.socket_radius), mass="0.01")

    # --- skin -----------------------------------------------------------------
    skin_layout = None
    mem_pairs = []
    tl = T.tiles
    if sensorised:
        nb_names, ng_names, nj_names, mk_names, axes = [], [], [], [], []
        for n in range(tl.n):
            j = int(tl.station[n])
            tag = f"m{i}_t{int(tl.row[n])}_{int(tl.column[n])}"
            pos = tl.node[n] - np.array([T.frame_x[j], 0, 0])
            nb = _sub(bodies[j], "body", name=f"{tag}_node", pos=_f(pos))
            dofs = [(f"{tag}_n", tl.normal[n], (-sk.max_indent, sk.max_bulge),
                     mod.tile_stiffness, mod.tile_damping)]
            if sk.shear:
                dofs += [(f"{tag}_s1", tl.t_circ[n], (-sk.max_shear, sk.max_shear),
                          sk.shear_stiffness, sk.shear_damping),
                         (f"{tag}_s2", tl.t_axial[n], (-sk.max_shear, sk.max_shear),
                          sk.shear_stiffness, sk.shear_damping)]
            for jn, ax, rng_, kk, dd in dofs:
                # keep omega*dt <= 0.7 for stiff tiles
                arm = max(sk.node_armature, kk * (cfg.timestep / 0.7) ** 2 - sk.node_mass)
                _sub(nb, "joint", name=jn, type="slide", axis=_f(ax), range=_f(rng_),
                     stiffness=_f(kk), damping=_f(dd), armature=_f(arm))
            _sub(nb, "geom", {"class": "skin"}, name=f"{tag}_geom",
                 size=_f(sk.contact_radius), mass=_f(sk.node_mass))
            _sub(nb, "geom", {"class": "marker"}, name=f"{tag}_marker",
                 pos=_f(tl.marker[n] - tl.node[n]))
            _sub(nb, "site", name=f"{tag}_site", size="0.001", group=G_SITE)
            nb_names.append(f"{tag}_node")
            ng_names.append(f"{tag}_geom")
            nj_names.append([d_[0] for d_ in dofs])
            mk_names.append(f"{tag}_marker")
            axes.append([d_[1] for d_ in dofs])
        skin_layout = SkinLayout(
            module_index=i, module_body=station_names[0], cameras=cam_names,
            camera_pos=cam_pos, camera_look=cam_look, node_bodies=nb_names,
            node_geoms=ng_names, node_joints=nj_names, dof_axes=np.array(axes),
            marker_geoms=mk_names, rest_pos=tl.node.copy(),
            marker_rest_pos=tl.marker.copy(), normals=tl.normal.copy(),
            ring=tl.row.copy(), phi=np.radians(tl.az), column=tl.column.copy(),
            bz=tl.bz.copy(), station=tl.station.copy())
        for p_, q_ in T.pairs:
            mem_pairs.append((f"{nb_names[p_][:-5]}_site", f"{nb_names[q_][:-5]}_site"))
    else:  # plain envelope over the body (cheap)
        r_env = float(np.mean(geo.r_outer(np.linspace(0, geo.L, 9))))
        m_skin = tl.n * sk.node_mass
        for j, s in enumerate(T.stations):
            z0, z1 = max(s.z0, geo.z_body0), min(s.z1, geo.z_body1)
            if z1 <= z0:
                continue
            x0, x1 = local(j, float(geo.X(z0))), local(j, float(geo.X(z1)))
            _sub(bodies[j], "geom", {"class": "band"}, name=f"m{i}_{s.name}_env",
                 type="cylinder", fromto=_f((x0, 0, 0, x1, 0, 0)), size=_f(r_env),
                 mass=_f(m_skin * (z1 - z0) / geo.L))

    ml = ModuleLayout(index=i, body=station_names[0], stations=station_names,
                      station_frame_x=T.frame_x.copy(), joints=joints,
                      tendons=[f"m{i}_tendon{k}" for k in range(len(act.azimuths_deg))],
                      actuators=[f"m{i}_motor{k}" for k in range(len(act.azimuths_deg))],
                      springs=[], imu_site=imu, cameras=cam_names, skin=skin_layout)
    return bodies[-1], ml, site_names, mem_pairs


def build_mjcf(cfg: Optional[SnakeConfig] = None,
               scene: Optional[SceneConfig] = None) -> Tuple[str, SnakeLayout]:
    cfg = cfg or SnakeConfig()
    scene = scene or SceneConfig()
    mod = cfg.module
    T = _ModuleTemplate(mod)
    geo, kin = T.geo, T.kin
    root = ET.Element("mujoco", model="softsnake")
    _header(root, cfg)
    wb = _sub(root, "worldbody")

    snake_x_min = -cfg.n_modules * mod.pitch - cfg.tail_length
    terrain = _scene(root, wb, scene, cfg, snake_x_min)

    z0 = cfg.spawn_height
    if z0 is None:
        z0 = max(mod.shoulder_radius, float(geo.r_outer(geo.L / 2))) + 0.003
        if scene.terrain == "texture":
            z0 += scene.texture_bump_radius

    # --- head (root) ---------------------------------------------------------
    hl, hw, hh = cfg.head_size
    head = _sub(wb, "body", name="head", pos=_f((0, 0, z0)))
    _sub(head, "freejoint", name="root")
    nose_x = 0.4 * hl
    _sub(head, "geom", {"class": "rigid"}, name="head_shell", type="ellipsoid",
         pos=_f((nose_x, 0, 0)), size=_f(cfg.head_size), mass=_f(0.85 * cfg.head_mass))
    _sub(head, "geom", {"class": "rigid"}, name="head_socket", type="cylinder",
         fromto=_f((-mod.socket_len, 0, 0, nose_x, 0, 0)), size=_f(mod.shoulder_radius - 0.002),
         mass=_f(0.15 * cfg.head_mass))
    for s, side in (("l", 1), ("r", -1)):
        _sub(head, "geom", {"class": "deco"}, name=f"eye_{s}", type="sphere",
             pos=_f((nose_x + 0.62 * hl, side * 0.5 * hw, 0.45 * hh)), size=_f(0.16 * hw),
             material="dark")
    tx = nose_x + 0.95 * hl
    _sub(head, "geom", {"class": "deco"}, name="tongue", type="capsule",
         fromto=_f((tx, 0, -0.2 * hh, tx + 0.35 * hl, 0, -0.2 * hh)), size="0.0015",
         rgba=".8 .1 .15 1")
    for s, side in (("l", 1), ("r", -1)):
        _sub(head, "geom", {"class": "deco"}, name=f"tongue_{s}", type="capsule",
             fromto=_f((tx + 0.35 * hl, 0, -0.2 * hh, tx + 0.5 * hl, side * 0.012, -0.2 * hh)),
             size="0.0012", rgba=".8 .1 .15 1")
    _sub(head, "camera", name="head_cam", pos=_f((nose_x + 0.9 * hl, 0, 0.3 * hh)),
         xyaxes=XYAXES[+1], fovy="80")
    _sub(head, "site", name="head_imu", pos="0 0 0", size="0.005", group=G_SITE)

    # --- module chain -----------------------------------------------------------
    parent = head
    modules, sites, mem = [], [], []
    for i in range(cfg.n_modules):
        pos_x = 0.0 if i == 0 else -mod.pitch - T.frame_x[-1]
        parent, ml, sn, mp = _add_module(parent, i, cfg, T, pos_x, i == cfg.n_modules - 1)
        modules.append(ml)
        sites.append(sn)
        mem.append(mp)

    # --- indenter (mocap) ---------------------------------------------------------
    indenter = None
    if scene.indenter:
        indenter = "indenter"
        ib = _sub(wb, "body", name=indenter, mocap="true",
                  pos=_f((float(geo.Xb(geo.L / 2)), 0, 0.35)))
        _sub(ib, "geom", WORLD_COL, name="indenter_tip", type="sphere",
             size=_f(scene.indenter_radius), material="metal", group=G_WORLD)
        _sub(ib, "geom", NO_COL, name="indenter_rod", type="cylinder",
             fromto=_f((0, 0, scene.indenter_radius, 0, 0, 0.15)), size="0.004",
             material="metal", group=G_WORLD)

    # --- tendons: drive cables, spring columns, skin folds -----------------------------
    sp = mod.springs
    ten = _sub(root, "tendon")
    n_st = len(T.stations)
    for ml, sn in zip(modules, sites):
        for k, tn in enumerate(ml.tendons):
            t = _sub(ten, "spatial", name=tn, width="0.0005", rgba=".95 .95 .3 1",
                     group=G_TENDON)
            for j in range(n_st):
                _sub(t, "site", site=sn[j][k])
        for j in range(n_st - 1):
            rest = abs(T.sites[j, 0, 0] - T.sites[j + 1, 0, 0])
            pre = T.spring_preload_sim[j]
            for k in range(len(ml.tendons)):
                name = f"m{ml.index}_spring{j}_{k}"
                t = _sub(ten, "spatial", name=name, stiffness=_f(sp.stiffness),
                         damping=_f(sp.damping),
                         springlength=_f((rest + pre, rest + pre)),
                         width=_f(sp.outer_diameter / 2), rgba=".7 .72 .75 .6",
                         group=G_TENDON)
                _sub(t, "site", site=sn[j][k])
                _sub(t, "site", site=sn[j + 1][k])
                ml.springs.append(name)
    for ml, mp in zip(modules, mem):
        for t_, (s1, s2) in enumerate(mp):
            tn = f"m{ml.index}_fold{t_}"
            spt = _sub(ten, "spatial", name=tn, stiffness=_f(mod.membrane_stiffness),
                       damping=_f(mod.skin.membrane_damping), width="0.0004",
                       rgba=".9 .3 .3 1", group=G_TENDON)
            _sub(spt, "site", site=s1)
            _sub(spt, "site", site=s2)
            ml.skin.tendons.append(tn)

    # --- motors: one-sided position servos on the tendon length ------------------------
    act_cfg = mod.actuation
    lo, hi = kin.ctrlrange()
    kp, kv = act_cfg.cable_stiffness, act_cfg.cable_damping
    act = _sub(root, "actuator")
    for ml in modules:
        for an, tn in zip(ml.actuators, ml.tendons):
            _sub(act, "general", name=an, tendon=tn, gaintype="fixed", gainprm=_f(kp),
                 biastype="affine", biasprm=_f((0, -kp, -kv)), ctrllimited="true",
                 ctrlrange=_f((lo, hi)), forcelimited="true",
                 forcerange=_f((-act_cfg.stall_pull, 0.0)))

    # --- sensors ------------------------------------------------------------------------
    sen = _sub(root, "sensor")
    _sub(sen, "framepos", name="head_pos", objtype="body", objname="head")
    _sub(sen, "framequat", name="head_quat", objtype="body", objname="head")
    _sub(sen, "velocimeter", name="head_vel", site="head_imu")
    _sub(sen, "gyro", name="head_gyro", site="head_imu")
    for ml in modules:
        for an, tn in zip(ml.actuators, ml.tendons):
            _sub(sen, "tendonpos", name=f"{tn}_len", tendon=tn)
            _sub(sen, "actuatorfrc", name=f"{an}_frc", actuator=an)
        _sub(sen, "framequat", name=f"m{ml.index}_quat", objtype="body", objname=ml.body)
        _sub(sen, "gyro", name=f"m{ml.index}_gyro", site=ml.imu_site)
        _sub(sen, "accelerometer", name=f"m{ml.index}_acc", site=ml.imu_site)

    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="unicode")
    layout = SnakeLayout(head_body="head", head_camera="head_cam", head_site="head_imu",
                         root_joint="root", modules=modules, indenter_body=indenter,
                         tendon_azimuths_deg=tuple(act_cfg.azimuths_deg),
                         terrain=terrain)
    return xml, layout
