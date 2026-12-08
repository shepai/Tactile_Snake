"""Offline tests: need only numpy (no mujoco).

    pytest -q tests
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from softsnake import (ModuleConfig, ModuleGeometry, SceneConfig, SnakeConfig,
                       TendonKinematics, build_mjcf, preset)
from softsnake.builder import _ModuleTemplate
from softsnake.geometry import camera_rotation
from softsnake.kinematics import slew_spools
from softsnake.tactile import project_points, splat_dots


def _names(root, tag):
    return [e.get("name") for e in root.iter(tag) if e.get("name")]


# --------------------------------------------------------------------------
# hardware numbers (v0.5 design, physical robot/params.scad)
# --------------------------------------------------------------------------
def test_matches_hardware_design():
    m = ModuleConfig()
    g = ModuleGeometry(m)
    assert m.pitch == pytest.approx(0.1805)
    assert m.body.gap == pytest.approx(0.02075)
    assert m.skin.tile_side == pytest.approx(0.01227, abs=1e-5)      # tri_S
    assert g.printed_length == pytest.approx(0.098)                  # body_len + tri_pre
    t = g.tiles()
    assert t.n == 360 and np.all(np.bincount(t.column) == 15)       # tri_tiles
    # the skin is the outermost surface: proud of the shoulders everywhere
    assert np.all(g.r_outer(t.bz) > m.shoulder_radius)
    assert g.r_inner(0) + m.skin.tile_thickness == pytest.approx(m.shoulder_radius)
    assert max(p[4] for p in g.rigid_parts()) <= m.shoulder_radius + 1e-12
    # tendons and the wire sheath (az 0) sit behind axial fold lines,
    # and no tile centroid is within 4 deg of one
    dA = 360 / m.skin.columns
    for az in tuple(m.actuation.azimuths_deg) + (0.0,):
        assert abs(az / dA - round(az / dA)) < 1e-9
        d = np.abs((t.az - az + 180) % 360 - 180)
        assert d.min() > 4.0
    # springs: 27 mm free length in the installed gaps (seats 2 / 0.8 mm)
    assert m.spring_preloads() == pytest.approx([0.00345, 0.00465, 0.00465, 0.00345])
    assert m.actuation.rated_pull == pytest.approx(21.0, abs=0.1)
    assert m.actuation.stall_pull == pytest.approx(84.0, abs=0.1)


def test_v04_reference_reproduces_print_table():
    """The v0.4 95A print (3 mm spring preload, no skin preload) reproduces
    its design table: 12 / 21.5 / 26 N at 10 / 20 / 25 deg."""
    from softsnake.config import V04_95A
    m = ModuleConfig()
    m.body.skin_bend_stiffness = V04_95A["skin_bend"]
    m.actuation.pretension = 3.0
    kin = TendonKinematics(m)
    pull = kin.single_tendon_pull(np.radians([10, 20, 25]))
    assert np.allclose(pull, (12, 21.5, 26), rtol=0.06), pull


@pytest.mark.parametrize("material,rel", [("tpu95a", 2.5), ("tpu85a", 1.1), ("tpu70a", 0.5)])
def test_material_presets_scale_from_v04_print(material, rel):
    kin = TendonKinematics(ModuleConfig(material=material))
    assert kin.skin_relative_stiffness() == pytest.approx(rel)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
@pytest.mark.parametrize("pod_end", ["front", "rear"])
def test_stations_and_tiles(pod_end):
    m = ModuleConfig(pod_end=pod_end)
    g = ModuleGeometry(m)
    st = g.stations()
    assert [s.kind for s in st][0] == ("pod" if pod_end == "front" else "ring")
    assert st[0].frame_x == 0.0
    fx = np.array([s.frame_x for s in st])
    assert np.all(np.diff(fx) < 0)                                 # front to back
    assert np.all(fx > -m.pitch)
    t = g.tiles()
    # tiles ride on the station whose x-range contains them
    for n in range(t.n):
        s = st[t.station[n]]
        lo, hi = sorted([float(g.X(s.z0)), float(g.X(s.z1))])
        assert lo <= g.Xb(t.bz[n]) <= hi
    # unit normals, orthogonal tangents, markers inside the inner face
    assert np.allclose(np.linalg.norm(t.normal, axis=1), 1)
    assert np.allclose(np.einsum("ij,ij->i", t.normal, t.t_circ), 0, atol=1e-12)
    r_mk = np.hypot(t.marker[:, 1], t.marker[:, 2])
    r_in = np.hypot(t.inner[:, 1], t.inner[:, 2])
    assert np.all(r_mk < r_in)
    # cones lean towards the ring camera
    ring_x = g.cameras()["ring"][0][0]
    assert np.all(np.abs(t.marker[:, 0] - ring_x) < np.abs(t.inner[:, 0] - ring_x))
    # contact spheres reach the fold ridges
    r_node = np.hypot(t.node[:, 1], t.node[:, 2])
    assert np.allclose(r_node + m.skin.contact_radius, g.r_outer(t.bz), atol=2e-4)
    # each tile has 3 fold neighbours, 2 at the cut ends
    pairs = g.tile_neighbours(t)
    deg = np.bincount(np.array(pairs).ravel(), minlength=t.n)
    assert set(deg) == {2, 3} and (deg == 2).sum() == 2 * m.skin.columns


def test_tendon_kinematics_match_chain_fk():
    """The linear bend map equals the discrete station chain the builder makes."""
    def Rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def Ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    for pod_end in ("front", "rear"):
        T = _ModuleTemplate(ModuleConfig(pod_end=pod_end))
        n = T.mod.body.n_gaps
        for pan, tilt, comp in [(0.3, -0.15, 0.004), (0.0, 0.45, 0.0), (-0.4, 0.1, 0.008)]:
            R, p, pts = np.eye(3), np.zeros(3), []
            for j in range(len(T.stations)):
                if j > 0:   # MuJoCo order: hinge z, hinge y, then slide (+ = compress)
                    p = p + R @ np.array([T.frame_x[j] - T.frame_x[j - 1], 0, 0])
                    R = R @ Rz(pan / n) @ Ry(tilt / n)
                    p = p + R @ np.array([comp / n, 0, 0])
                pts.append([p + R @ (T.sites[j, k] - [T.frame_x[j], 0, 0]) for k in range(4)])
            L = np.linalg.norm(np.diff(np.array(pts), axis=0), axis=2).sum(0)
            assert np.allclose(L, T.kin.lengths(pan, tilt, comp), atol=3e-4)
            assert np.allclose(T.kin.bend_from_lengths(L), [pan, tilt, comp], atol=2e-3)


def test_kinematics_round_trip_and_limits():
    kin = TendonKinematics(ModuleConfig())
    q = np.array([[0.2, -0.1, 0.003], [0.0, 0.0, 0.0], [-0.3, 0.2, 0.008]])
    s = kin.spool_from_bend(q[:, 0], q[:, 1], q[:, 2])
    assert np.allclose(kin.bend_from_spool(s), q)
    assert np.allclose(kin.spool_from_bend(0, 0, 0), 0)
    pan, tilt, comp = kin.clamp_bend(1.0, 1.0, 0.0)
    assert math.hypot(pan, tilt) == pytest.approx(math.radians(24))     # full length
    pan, tilt, comp = kin.clamp_bend(1.0, 1.0, 0.0025)
    assert math.hypot(pan, tilt) == pytest.approx(math.radians(27))     # half way
    pan, tilt, comp = kin.clamp_bend(1.0, 1.0, 0.05)
    assert math.hypot(pan, tilt) == pytest.approx(math.radians(30))
    assert comp == kin.c_max
    lo, hi = kin.ctrlrange()
    assert lo < kin.L0 - kin.pre_len < hi
    # every clamped command stays inside the actuator range
    for a in np.linspace(0, 2 * math.pi, 13):
        p, t, c = kin.clamp_bend(math.cos(a), math.sin(a), 1.0)
        assert math.hypot(p, t) == pytest.approx(kin.theta_hi)
        ctrl = kin.ctrl_from_spool(kin.spool_from_bend(p, t, c))
        assert np.all((ctrl >= lo) & (ctrl <= hi))


def test_motor_slew():
    act = ModuleConfig().actuation
    w0 = act.motor_rpm * 2 * math.pi / 60
    cur, tgt = np.zeros(4), np.array([10.0, -10.0, 0.001, 10.0])
    ten = np.array([0.0, 0.0, 0.0, act.stall_pull])
    nxt = slew_spools(cur, tgt, ten, 0.01, act)
    assert nxt[0] == pytest.approx(w0 * 0.01)        # reel in at full speed, no load
    assert nxt[1] == pytest.approx(-w0 * 0.01)       # pay out
    assert nxt[2] == pytest.approx(0.001)            # reaches a near target
    assert nxt[3] == pytest.approx(0.0)              # stalled
    act.speed_limit = False
    assert np.allclose(slew_spools(cur, tgt, ten, 0.01, act), tgt)


# --------------------------------------------------------------------------
# MJCF
# --------------------------------------------------------------------------
@pytest.mark.parametrize("shear", [False, True])
@pytest.mark.parametrize("terrain", ["flat", "pegs", "rubble", "texture"])
def test_xml_cross_references(shear, terrain):
    cfg = SnakeConfig(n_modules=3, sensorised=[0, 2])
    cfg.module.skin.shear = shear
    xml, lay = build_mjcf(cfg, SceneConfig(terrain=terrain))
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    joints = set(_names(wb, "joint")) | set(_names(wb, "freejoint"))
    sites, bodies = set(_names(wb, "site")), set(_names(wb, "body"))
    geoms, cams = set(_names(wb, "geom")), set(_names(wb, "camera"))
    tendons = set(_names(root.find("tendon"), "spatial"))
    acts = set(_names(root.find("actuator"), "general"))
    for tag in ("joint", "site", "body", "geom", "camera"):   # unique names
        n = _names(wb, tag)
        assert len(n) == len(set(n)), tag
    for sp in root.iter("spatial"):
        ss = [s.get("site") for s in sp.iter("site")]
        assert len(ss) >= 2 and set(ss) <= sites
    for a in root.find("actuator"):
        assert a.get("tendon") in tendons
        lo, hi = map(float, a.get("forcerange").split())
        assert hi == 0.0 and lo < 0                         # cables only pull
    for s in root.find("sensor"):
        for k, pool in (("joint", joints), ("site", sites), ("actuator", acts),
                        ("tendon", tendons)):
            if s.get(k):
                assert s.get(k) in pool, (s.tag, s.get(k))
        if s.get("objtype") == "body":
            assert s.get("objname") in bodies
    for m in lay.modules:
        assert len(m.joints) == cfg.module.body.n_gaps
        assert all(set(g) <= joints for g in m.joints)
        assert set(m.actuators) <= acts and set(m.tendons) <= tendons
        assert set(m.springs) <= tendons and len(m.springs) == 16
        assert set(m.stations) <= bodies and set(m.cameras.values()) <= cams
        if m.skin is not None:
            assert set(m.skin.marker_geoms) <= geoms
            assert set(m.skin.node_bodies) <= bodies
            assert set(m.skin.tendons) <= tendons
            for nj in m.skin.node_joints:
                assert set(nj) <= joints and len(nj) == (3 if shear else 1)
    assert lay.modules[1].skin is None and lay.modules[0].skin is not None
    # every moving body has mass
    for b in wb.iter("body"):
        if b.get("mocap") == "true":
            continue
        own = [g for g in b.findall("geom")]
        assert own, b.get("name")


def test_springs_preloaded_and_pretension_balances():
    m = ModuleConfig()
    T = _ModuleTemplate(m)
    xml, lay = build_mjcf(SnakeConfig(n_modules=1))
    root = ET.fromstring(xml)
    rest = {s.get("name"): float(s.get("springlength").split()[0]) for s in root.iter("spatial")
            if "spring" in s.get("name")}
    gaps = np.abs(np.diff(T.sites[:, 0, 0]))
    for name, L in rest.items():
        j = int(name.split("spring")[1].split("_")[0])
        assert L == pytest.approx(gaps[j] + T.spring_preload_sim[j])
    # at rest each cable is pulled pre_len short -> holds the mean axial push of
    # one spring column plus a quarter of the compressed skin
    push = (m.springs.stiffness * np.mean(m.spring_preloads())
            + m.skin_axial_stiffness * m.skin.printed_extra / 4)
    assert m.actuation.cable_stiffness * T.kin.pre_len == pytest.approx(push)
    comp = [j for j in root.iter("joint") if j.get("name", "").endswith("_comp")]
    assert all(float(j.get("springref")) == pytest.approx(-m.skin.printed_extra / 4) for j in comp)


def test_markers_visible_at_rest_from_both_cameras():
    m = ModuleConfig()
    g = ModuleGeometry(m)
    t = g.tiles()
    c = m.camera
    for name, (pos, look, _) in g.cameras().items():
        p_cam = (t.marker - pos) @ camera_rotation(look)
        _, vis, _ = project_points(p_cam, c.width, c.height, "fisheye",
                                   fisheye_fov_deg=c.fisheye_fov_deg)
        assert vis.all(), name


def test_projection_conventions():
    # point straight ahead of a MuJoCo camera (-z) lands in the image centre
    uv, vis, _ = project_points(np.array([[0, 0, -1.0]]), 161, 121, "pinhole", 90)
    assert vis[0] and np.allclose(uv[0], [80, 60])
    # +y in camera frame is image up (smaller v), +x is right
    uv, _, _ = project_points(np.array([[0.1, 0.1, -1.0]]), 161, 121, "pinhole", 90)
    assert uv[0, 0] > 80 and uv[0, 1] < 60
    # fisheye sees past 90 degrees, pinhole doesn't
    side = np.array([[1.0, 0, 0.2]])
    assert project_points(side, 160, 120, "fisheye", fisheye_fov_deg=220)[1][0]
    assert not project_points(side, 160, 120, "pinhole", 120)[1][0]
    img = splat_dots(np.array([[10.0, 10.0]]), np.array([2.0]), 32, 24)
    assert img.shape == (24, 32) and img[10, 10] == 255
    # camera_rotation matches the MJCF xyaxes: looking +x maps +x to -z_cam
    assert np.allclose(np.array([1.0, 0, 0]) @ camera_rotation(+1), [0, 0, -1])
    assert np.allclose(np.array([-1.0, 0, 0]) @ camera_rotation(-1), [0, 0, -1])


def test_gaits_shapes():
    for k in ("lateral", "sidewinding", "rolling", "vertical", "rectilinear", "still"):
        g = preset(k)(1.3, 5)
        assert set(g) == {"pan", "tilt", "comp"}
        assert all(v.shape == (5,) for v in g.values())
        assert np.all(g["comp"] >= 0)
    assert np.allclose(preset("lateral")(0.0, 4)["pan"], 0)   # ramps in


def test_gait_presets_within_hardware_limits():
    m = ModuleConfig()
    kin = TendonKinematics(m)
    w0 = m.actuation.motor_rpm * 2 * math.pi / 60 * m.actuation.spool_radius  # tendon m/s
    for k in ("lateral", "sidewinding", "rolling", "vertical", "rectilinear"):
        g = preset(k)
        ts = np.linspace(2, 2 + 1 / g.frequency, 200)
        q = np.array([[g(t, 6)[c] for c in ("pan", "tilt", "comp")] for t in ts])  # (T,3,6)
        assert np.hypot(q[:, 0], q[:, 1]).max() <= kin.theta_max
        L = kin.lengths(q[:, 0], q[:, 1], q[:, 2])
        rate = np.abs(np.diff(L, axis=0)).max() / (ts[1] - ts[0])
        assert rate < 0.8 * w0, (k, rate, w0)
