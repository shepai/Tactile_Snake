"""Offline tests: need only numpy (no mujoco).

    pytest -q tests
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from softsnake import SceneConfig, SnakeConfig, build_mjcf, preset, skin_geometry
from softsnake.builder import skin_neighbours
from softsnake.tactile import project_points, splat_dots


# --------------------------------------------------------------------------
# offline (no mujoco)
# --------------------------------------------------------------------------
def _names(root, tag):
    return [e.get("name") for e in root.iter(tag) if e.get("name")]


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
    acts = set(_names(root.find("actuator"), "position"))
    for tag in ("joint", "site", "body", "geom", "camera"):   # unique names
        n = _names(wb, tag)
        assert len(n) == len(set(n)), tag
    for sp in root.iter("spatial"):
        for s in sp.iter("site"):
            assert s.get("site") in sites
    for p in root.find("actuator"):
        assert p.get("joint") in joints
    for s in root.find("sensor"):
        for k, pool in (("joint", joints), ("site", sites), ("actuator", acts)):
            if s.get(k):
                assert s.get(k) in pool, (s.tag, s.get(k))
        if s.get("objtype") == "body":
            assert s.get("objname") in bodies
    for m in lay.modules:
        assert set(m.joints) <= joints and set(m.actuators) <= acts
        assert m.camera in cams
        if m.skin is not None:
            assert set(m.skin.marker_geoms) <= geoms
            assert set(m.skin.node_bodies) <= bodies
            for nj in m.skin.node_joints:
                assert set(nj) <= joints and len(nj) == (3 if shear else 1)
    assert lay.modules[1].skin is None and lay.modules[0].skin is not None


def test_skin_geometry_inside_bulb():
    mod = SnakeConfig().module
    pos, n, t1, t2, ring, phi = skin_geometry(mod)
    sk = mod.skin
    assert len(pos) == sk.rings * sk.nodes_per_ring
    a, R, cx = mod.bulb_half_length, mod.bulb_radius, mod.bulb_center_x
    outer = pos + sk.node_radius * n                       # outer skin points
    q = ((outer[:, 0] - cx) / a) ** 2 + (outer[:, 1] ** 2 + outer[:, 2] ** 2) / R ** 2
    assert np.allclose(q, 1.0, atol=1e-9)                 # on the spheroid
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    assert np.allclose(np.einsum("ij,ij->i", n, t1), 0, atol=1e-9)
    assert np.allclose(np.einsum("ij,ij->i", n, t2), 0, atol=1e-9)
    # nodes stay within the module (between its two connectors)
    assert pos[:, 0].max() < 0 and pos[:, 0].min() > -mod.pitch
    pairs = skin_neighbours(pos, ring, sk)
    lens = np.array([np.linalg.norm(pos[i] - pos[j]) for i, j in pairs])
    assert lens.min() > 1e-3 and lens.max() < 0.05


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


def test_markers_visible_at_rest():
    """Most markers should be inside the internal fisheye's field of view."""
    mod = SnakeConfig().module
    xml, lay = build_mjcf(SnakeConfig(n_modules=1))
    sk = lay.modules[0].skin
    # camera looks +x in module frame: camera-frame = (-y, z, -x) of module frame
    rel = sk.marker_rest_pos - sk.camera_pos
    p_cam = np.stack([-rel[:, 1], rel[:, 2], -rel[:, 0]], axis=1)
    c = mod.camera
    _, vis, _ = project_points(p_cam, c.width, c.height, "fisheye",
                               fisheye_fov_deg=c.fisheye_fov_deg)
    assert vis.mean() > 0.85


def test_gaits_shapes():
    for k in ("lateral", "sidewinding", "rolling", "vertical", "still"):
        g = preset(k)(1.3, 5)
        assert set(g) == {"pan", "tilt", "roll"}
        assert all(v.shape == (5,) for v in g.values())
    assert np.allclose(preset("lateral")(0.0, 4)["pan"], 0)   # ramps in
