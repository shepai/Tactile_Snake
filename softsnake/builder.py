"""Procedural MJCF generator for the modular soft tactile snake.

`build_mjcf(cfg, scene)` returns the XML string and a `SnakeLayout` that
records every name the simulator needs (joints, actuators, skin nodes,
markers, cameras), so nothing downstream has to parse names.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .config import ModuleConfig, SceneConfig, SkinConfig, SnakeConfig

# Collision bits: robot geoms (contype 2, conaffinity 1) never collide with
# each other but do collide with the world (contype 1, conaffinity 1).
ROBOT_COL = {"contype": "2", "conaffinity": "1"}
WORLD_COL = {"contype": "1", "conaffinity": "1"}
NO_COL = {"contype": "0", "conaffinity": "0"}

# Geom groups (MuJoCo viewer toggles 0-5)
G_WORLD, G_SKIN, G_CORE, G_TENDON, G_MARKER, G_SITE = 0, 1, 2, 3, 4, 5

# Camera looking along +x of its parent body, image "up" = +z.
LOOK_FORWARD = "0 -1 0 0 0 1"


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
    camera: str
    camera_pos: np.ndarray          # in module frame
    node_bodies: List[str]
    node_geoms: List[str]
    node_joints: List[List[str]]    # per node: [radial, (shear1, shear2)]
    dof_axes: np.ndarray            # (n_nodes, n_dof, 3) in module frame
    marker_geoms: List[str]
    rest_pos: np.ndarray            # node centres, module frame (n, 3)
    marker_rest_pos: np.ndarray     # markers, module frame (n, 3)
    normals: np.ndarray             # outward normals (n, 3)
    ring: np.ndarray                # ring index per node
    phi: np.ndarray                 # angle around the snake axis per node
    tendons: List[str] = field(default_factory=list)

    @property
    def n_nodes(self) -> int:
        return len(self.node_bodies)


@dataclass
class ModuleLayout:
    index: int
    body: str
    joints: List[str]
    actuators: List[str]
    imu_site: str
    camera: str
    skin: Optional[SkinLayout]


@dataclass
class SnakeLayout:
    head_body: str
    head_camera: str
    head_site: str
    root_joint: str
    joint_types: List[str]
    modules: List[ModuleLayout]
    indenter_body: Optional[str]


# --------------------------------------------------------------------------
# Skin geometry
# --------------------------------------------------------------------------
def skin_geometry(mod: ModuleConfig):
    """Node rest positions on a prolate spheroid bulb, in the module frame.

    Returns pos, normal, t_circ, t_axial, ring, phi (all numpy arrays)."""
    sk: SkinConfig = mod.skin
    a, R = mod.bulb_half_length, mod.bulb_radius
    cx = mod.bulb_center_x
    thetas = np.linspace(sk.theta_min, math.pi - sk.theta_min, sk.rings)
    pos, nrm, t1, t2, ring, phis = [], [], [], [], [], []
    for j, th in enumerate(thetas):
        off = 0.5 if (sk.hex_offset and j % 2 == 1) else 0.0
        for k in range(sk.nodes_per_ring):
            ph = 2.0 * math.pi * (k + off) / sk.nodes_per_ring
            surf = np.array([cx + a * math.cos(th),
                             R * math.sin(th) * math.cos(ph),
                             R * math.sin(th) * math.sin(ph)])
            n = np.array([math.cos(th) / a,
                          math.sin(th) * math.cos(ph) / R,
                          math.sin(th) * math.sin(ph) / R])
            n /= np.linalg.norm(n)
            tc = np.array([0.0, -math.sin(ph), math.cos(ph)])
            ta = np.cross(n, tc)
            ta /= np.linalg.norm(ta)
            # node sphere sits just inside the bulb so its outer edge is the skin
            pos.append(surf - sk.node_radius * n)
            nrm.append(n)
            t1.append(tc)
            t2.append(ta)
            ring.append(j)
            phis.append(ph)
    return (np.array(pos), np.array(nrm), np.array(t1), np.array(t2),
            np.array(ring), np.array(phis))


def skin_neighbours(pos: np.ndarray, ring: np.ndarray, sk: SkinConfig):
    """Pairs of node indices joined by membrane tendons."""
    pairs = []
    n_per = sk.nodes_per_ring
    for j in range(sk.rings):
        idx = np.where(ring == j)[0]
        for k in range(n_per):                       # around the ring
            pairs.append((idx[k], idx[(k + 1) % n_per]))
        if j + 1 < sk.rings:                         # to the next ring
            nxt = np.where(ring == j + 1)[0]
            n_links = 2 if sk.hex_offset else 1
            for i in idx:
                d = np.linalg.norm(pos[nxt] - pos[i], axis=1)
                for m in np.argsort(d)[:n_links]:
                    pairs.append((i, nxt[m]))
    return pairs


# --------------------------------------------------------------------------
# MJCF
# --------------------------------------------------------------------------
def _sub(parent, tag, attrs=None, **kw):
    a = dict(attrs or {})
    a.update({k: str(v) for k, v in kw.items()})
    return ET.SubElement(parent, tag, a)


def _header(root, cfg: SnakeConfig):
    cam = cfg.module.camera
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
    _sub(asset, "material", name="dark", rgba=".12 .12 .13 1")

    sk = cfg.module.skin
    d = _sub(root, "default")
    d_skin = _sub(d, "default", {"class": "skin"})
    _sub(d_skin, "geom", ROBOT_COL, type="sphere", condim="3", group=G_SKIN,
         friction=_f(sk.friction), solref=_f(sk.solref), solimp=".9 .95 .001",
         rgba=_f(sk.rgba))
    d_mark = _sub(d, "default", {"class": "marker"})
    _sub(d_mark, "geom", NO_COL, type="sphere", group=G_MARKER,
         size=_f(sk.marker_radius), rgba=_f(sk.marker_rgba))
    d_core = _sub(d, "default", {"class": "core"})
    _sub(d_core, "geom", NO_COL, group=G_CORE, material="metal")
    d_rigid = _sub(d, "default", {"class": "rigid"})
    _sub(d_rigid, "geom", ROBOT_COL, condim="3", group=G_SKIN,
         friction=_f(sk.friction), solref=_f(sk.solref), material="dark")
    d_deco = _sub(d, "default", {"class": "deco"})
    _sub(d_deco, "geom", NO_COL, group=G_SKIN, mass="0.0001")


def _scene(wb, scene: SceneConfig, cfg: SnakeConfig, snake_x_min: float):
    # plain light (no 'directional'/'type' attr: those changed across MuJoCo 3.x)
    _sub(wb, "light", name="sun", pos="0 0 5", dir="0 0 -1", cutoff="60",
         diffuse=".7 .7 .7", castshadow="true")
    _sub(wb, "geom", WORLD_COL, name="floor", type="plane", size="0 0 .05",
         material="grid", friction=_f(scene.floor_friction), group=G_WORLD)
    rng = np.random.default_rng(scene.seed)
    clear_r = cfg.module.bulb_radius + 0.06

    def clear(x, y):  # keep the spawn line free
        return not (snake_x_min - 0.05 < x < 0.12 and abs(y) < clear_r)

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
    elif scene.terrain != "flat":
        raise ValueError(f"unknown terrain {scene.terrain!r}")


def _add_module(parent, i: int, cfg: SnakeConfig, pos_x: float, is_last: bool):
    mod = cfg.module
    sk = mod.skin
    a, R = mod.bulb_half_length, mod.bulb_radius
    nl, nr = mod.neck_length, mod.neck_radius
    cx = mod.bulb_center_x
    front_cap, rear_cap = cx + a, cx - a
    name = f"module{i}"
    body = _sub(parent, "body", name=name, pos=_f((pos_x, 0, 0)))

    # --- pan / tilt / roll servo joints at the front connector -----------
    joint_names = []
    for jc in mod.joints:
        jn = f"m{i}_{jc.name}"
        r = math.radians(jc.range_deg)
        _sub(body, "joint", name=jn, type="hinge", pos="0 0 0", axis=_f(jc.axis),
             range=_f((-r, r)), damping=_f(jc.damping), armature=_f(jc.armature))
        joint_names.append(jn)

    # --- rigid core ---------------------------------------------------------
    cm = mod.core_mass
    # connector flange (the ring between bulbs) with its pins / bus
    _sub(body, "geom", {"class": "rigid"}, name=f"m{i}_flange", type="cylinder",
         fromto=_f((0, 0, 0, -0.006, 0, 0)), size=_f(mod.flange_radius),
         mass=_f(0.10 * cm), material="metal")
    for p in range(4):
        ang = p * math.pi / 2 + math.pi / 4
        y, z = 0.6 * mod.flange_radius * math.cos(ang), 0.6 * mod.flange_radius * math.sin(ang)
        _sub(body, "geom", {"class": "deco"}, name=f"m{i}_pin{p}", type="cylinder",
             fromto=_f((0.003, y, z, 0.0, y, z)), size="0.0018", material="dark")
    _sub(body, "geom", {"class": "deco"}, name=f"m{i}_bus", type="cylinder",
         fromto=_f((0.003, 0, 0, 0.0, 0, 0)), size="0.004", rgba=".8 .6 .2 1")
    # front neck into the bulb
    _sub(body, "geom", {"class": "rigid"}, name=f"m{i}_neck_front", type="cylinder",
         fromto=_f((-0.006, 0, 0, front_cap - 0.1 * a, 0, 0)), size=_f(nr),
         mass=_f(0.12 * cm), material="metal")
    # pan/tilt/roll servo box, towards the front of the bulb
    _sub(body, "geom", {"class": "core"}, name=f"m{i}_ptr_box", type="box",
         pos=_f((cx + 0.45 * a, 0, 0)), size=_f((0.32 * a, 0.45 * R, 0.45 * R)),
         mass=_f(0.50 * cm), material="dark")
    # rear neck out to the next connector
    _sub(body, "geom", {"class": "rigid"}, name=f"m{i}_neck_rear", type="cylinder",
         fromto=_f((rear_cap + 0.1 * a, 0, 0, -mod.pitch, 0, 0)), size=_f(nr),
         mass=_f(0.13 * cm), material="metal")
    # internal tactile camera, at the rear of the bulb looking forward
    cam_x = rear_cap + mod.camera.inset * a
    _sub(body, "geom", {"class": "core"}, name=f"m{i}_cam_housing", type="cylinder",
         fromto=_f((cam_x - 0.012, 0, 0, cam_x - 0.002, 0, 0)), size="0.009",
         mass=_f(0.15 * cm))
    cam_name = f"m{i}_tactcam"
    _sub(body, "camera", name=cam_name, pos=_f((cam_x, 0, 0)), xyaxes=LOOK_FORWARD,
         fovy=_f(mod.camera.fovy_deg))
    imu = f"m{i}_imu"
    _sub(body, "site", name=imu, pos=_f((cx, 0, 0)), size="0.005", group=G_SITE)

    if is_last:  # tail
        L = cfg.tail_length
        segs = [(0.0, 0.35, 0.9), (0.35, 0.7, 0.6), (0.7, 1.0, 0.3)]
        for s, (u0, u1, rr) in enumerate(segs):
            _sub(body, "geom", {"class": "rigid"}, name=f"tail{s}", type="capsule",
                 fromto=_f((-mod.pitch - u0 * L, 0, 0.15 * u0 * L,
                            -mod.pitch - u1 * L, 0, 0.15 * u1 * L)),
                 size=_f(rr * nr), mass="0.01", rgba=_f(sk.rgba))

    # --- skin -----------------------------------------------------------------
    skin_layout = None
    tendon_pairs = []
    if cfg.is_sensorised(i):
        pos, nrm, t1, t2, ring, phi = skin_geometry(mod)
        nb_names, ng_names, nj_names, mk_names, axes, mk_pos = [], [], [], [], [], []
        for n in range(len(pos)):
            j, k = int(ring[n]), n - int(np.argmax(ring == ring[n]))
            tag = f"m{i}_r{j}_{k}"
            nb = _sub(body, "body", name=f"{tag}_node", pos=_f(pos[n]))
            dofs = [(f"{tag}_rad", nrm[n], (-sk.max_indent, sk.max_bulge),
                     sk.normal_stiffness, sk.normal_damping)]
            if sk.shear:
                dofs += [(f"{tag}_sh1", t1[n], (-sk.max_shear, sk.max_shear),
                          sk.shear_stiffness, sk.shear_damping),
                         (f"{tag}_sh2", t2[n], (-sk.max_shear, sk.max_shear),
                          sk.shear_stiffness, sk.shear_damping)]
            for jn, ax, rng_, kk, dd in dofs:
                _sub(nb, "joint", name=jn, type="slide", axis=_f(ax), range=_f(rng_),
                     stiffness=_f(kk), damping=_f(dd), armature=_f(sk.node_armature))
            _sub(nb, "geom", {"class": "skin"}, name=f"{tag}_geom",
                 size=_f(sk.node_radius), mass=_f(sk.node_mass))
            mk_off = -sk.marker_depth * sk.node_radius * nrm[n]
            _sub(nb, "geom", {"class": "marker"}, name=f"{tag}_marker", pos=_f(mk_off))
            _sub(nb, "site", name=f"{tag}_site", size="0.001", group=G_SITE)
            nb_names.append(f"{tag}_node")
            ng_names.append(f"{tag}_geom")
            nj_names.append([d_[0] for d_ in dofs])
            mk_names.append(f"{tag}_marker")
            axes.append([d_[1] for d_ in dofs])
            mk_pos.append(pos[n] + mk_off)
        skin_layout = SkinLayout(
            module_index=i, module_body=name, camera=cam_name,
            camera_pos=np.array([cam_x, 0.0, 0.0]),
            node_bodies=nb_names, node_geoms=ng_names, node_joints=nj_names,
            dof_axes=np.array(axes), marker_geoms=mk_names, rest_pos=pos,
            marker_rest_pos=np.array(mk_pos), normals=nrm, ring=ring, phi=phi)
        for p_, q_ in skin_neighbours(pos, ring, sk):
            tendon_pairs.append((f"{nb_names[p_][:-5]}_site", f"{nb_names[q_][:-5]}_site"))
    else:
        _sub(body, "geom", {"class": "rigid"}, name=f"m{i}_shell", type="ellipsoid",
             pos=_f((cx, 0, 0)), size=_f((a, R, R)), mass=_f(mod.rigid_shell_mass),
             rgba=_f(sk.rgba))

    actuators = [f"{jn}_servo" for jn in joint_names]
    ml = ModuleLayout(index=i, body=name, joints=joint_names, actuators=actuators,
                      imu_site=imu, camera=cam_name, skin=skin_layout)
    return body, ml, tendon_pairs


def build_mjcf(cfg: Optional[SnakeConfig] = None,
               scene: Optional[SceneConfig] = None) -> Tuple[str, SnakeLayout]:
    cfg = cfg or SnakeConfig()
    scene = scene or SceneConfig()
    mod = cfg.module
    root = ET.Element("mujoco", model="softsnake")
    _header(root, cfg)
    wb = _sub(root, "worldbody")

    hl, hw, hh = cfg.head_size
    first_x = -hl - 0.5 * mod.neck_length
    snake_x_min = first_x - cfg.n_modules * mod.pitch - cfg.tail_length
    _scene(wb, scene, cfg, snake_x_min)

    z0 = cfg.spawn_height
    if z0 is None:
        z0 = mod.bulb_radius + 0.005
        if scene.terrain == "texture":
            z0 += scene.texture_bump_radius

    # --- head (root) ---------------------------------------------------------
    head = _sub(wb, "body", name="head", pos=_f((0, 0, z0)))
    _sub(head, "freejoint", name="root")
    _sub(head, "geom", {"class": "rigid"}, name="head_shell", type="ellipsoid",
         size=_f(cfg.head_size), mass=_f(cfg.head_mass), rgba=_f(mod.skin.rgba))
    for s, side in (("l", 1), ("r", -1)):
        _sub(head, "geom", {"class": "deco"}, name=f"eye_{s}", type="sphere",
             pos=_f((0.62 * hl, side * 0.5 * hw, 0.45 * hh)), size=_f(0.18 * hw),
             material="dark")
    # forked tongue
    _sub(head, "geom", {"class": "deco"}, name="tongue", type="capsule",
         fromto=_f((hl * 0.95, 0, -0.2 * hh, hl * 1.35, 0, -0.2 * hh)), size="0.0015",
         rgba=".8 .1 .15 1")
    for s, side in (("l", 1), ("r", -1)):
        _sub(head, "geom", {"class": "deco"}, name=f"tongue_{s}", type="capsule",
             fromto=_f((hl * 1.35, 0, -0.2 * hh, hl * 1.5, side * 0.012, -0.2 * hh)),
             size="0.0012", rgba=".8 .1 .15 1")
    _sub(head, "geom", {"class": "rigid"}, name="head_neck", type="cylinder",
         fromto=_f((-0.8 * hl, 0, 0, first_x, 0, 0)), size=_f(mod.neck_radius),
         mass="0.02", material="metal")
    _sub(head, "camera", name="head_cam", pos=_f((0.9 * hl, 0, 0.3 * hh)),
         xyaxes=LOOK_FORWARD, fovy="80")
    _sub(head, "site", name="head_imu", pos="0 0 0", size="0.005", group=G_SITE)

    # --- module chain -----------------------------------------------------------
    parent, x = head, first_x
    modules, tendons = [], []
    for i in range(cfg.n_modules):
        parent, ml, tp = _add_module(parent, i, cfg, x, i == cfg.n_modules - 1)
        modules.append(ml)
        tendons.append((ml, tp))
        x = -mod.pitch

    # --- indenter (mocap) ---------------------------------------------------------
    indenter = None
    if scene.indenter:
        indenter = "indenter"
        ib = _sub(wb, "body", name=indenter, mocap="true",
                  pos=_f((first_x + mod.bulb_center_x, 0, 0.35)))
        _sub(ib, "geom", WORLD_COL, name="indenter_tip", type="sphere",
             size=_f(scene.indenter_radius), material="metal", group=G_WORLD)
        _sub(ib, "geom", NO_COL, name="indenter_rod", type="cylinder",
             fromto=_f((0, 0, scene.indenter_radius, 0, 0, 0.15)), size="0.004",
             material="metal", group=G_WORLD)

    # --- membrane tendons -------------------------------------------------------------
    sk = mod.skin
    if any(tp for _, tp in tendons):
        ten = _sub(root, "tendon")
        for ml, tp in tendons:
            for t, (s1, s2) in enumerate(tp):
                tn = f"m{ml.index}_mem{t}"
                sp = _sub(ten, "spatial", name=tn, stiffness=_f(sk.membrane_stiffness),
                          damping=_f(sk.membrane_damping), width="0.0006",
                          rgba=".9 .3 .3 1", group=G_TENDON)
                _sub(sp, "site", site=s1)
                _sub(sp, "site", site=s2)
                ml.skin.tendons.append(tn)

    # --- servos -------------------------------------------------------------------------
    act = _sub(root, "actuator")
    for ml in modules:
        for jn, an, jc in zip(ml.joints, ml.actuators, mod.joints):
            r = math.radians(jc.range_deg)
            _sub(act, "position", name=an, joint=jn, kp=_f(jc.kp),
                 ctrlrange=_f((-r, r)),
                 forcerange=_f((-jc.force_limit, jc.force_limit)))

    # --- sensors ------------------------------------------------------------------------
    sen = _sub(root, "sensor")
    _sub(sen, "framepos", name="head_pos", objtype="body", objname="head")
    _sub(sen, "framequat", name="head_quat", objtype="body", objname="head")
    _sub(sen, "velocimeter", name="head_vel", site="head_imu")
    _sub(sen, "gyro", name="head_gyro", site="head_imu")
    for ml in modules:
        for jn, an in zip(ml.joints, ml.actuators):
            _sub(sen, "jointpos", name=f"{jn}_pos", joint=jn)
            _sub(sen, "jointvel", name=f"{jn}_vel", joint=jn)
            _sub(sen, "actuatorfrc", name=f"{an}_frc", actuator=an)
        _sub(sen, "framequat", name=f"m{ml.index}_quat", objtype="body", objname=ml.body)
        _sub(sen, "gyro", name=f"m{ml.index}_gyro", site=ml.imu_site)
        _sub(sen, "accelerometer", name=f"m{ml.index}_acc", site=ml.imu_site)

    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="unicode")
    layout = SnakeLayout(head_body="head", head_camera="head_cam", head_site="head_imu",
                         root_joint="root", joint_types=[j.name for j in mod.joints],
                         modules=modules, indenter_body=indenter)
    return xml, layout
