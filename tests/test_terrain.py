"""Procedural terrains and the task route (numpy only, no mujoco)."""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from softsnake import ModuleGeometry, SceneConfig, SnakeConfig, build_mjcf
from softsnake.terrain import SEGMENTS, TERRAINS, build_terrain, mat2quat, rot_y, rot_z

R_SNAKE = 0.0438      # v0.5 skin, mid-body


def corners(p):
    s = np.array(p.size)
    return np.array([[i * s[0], j * s[1], k * s[2]] for i in (-1, 1) for j in (-1, 1)
                     for k in (-1, 1)]) @ p.R.T + p.pos


@pytest.mark.parametrize("name", sorted(TERRAINS))
@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_terrains_build_and_leave_spawn_clear(name, d):
    T = build_terrain(name, d, seed=3, behind=1.6)
    assert T.length > T.start_s + 2.0
    assert np.all(np.isfinite(T.path))
    assert T.segments[0][0] == "start" and T.segments[-1][0] == "finish"
    # the spawn corridor (x <= 0.25, |y| < 0.3) holds no geometry
    for p in T.prims:
        if p.kind == "box":
            x_lo = corners(p)[:, 0].min()
        else:                       # cylinder: axis = local z, radius r, half-length h
            r, h = p.size
            ax = abs(p.R[0, 2])
            x_lo = p.pos[0] - ax * h - r * math.sqrt(max(0.0, 1 - ax * ax))
        assert x_lo > 0.25, (name, p.tag, x_lo)
    for h in T.hfields:
        assert h.pos[0] - h.half_x > 0.25
        assert h.data.min() >= 0 and h.data.max() <= 1
    # the route ends back on the floor, and progress runs 0 .. length
    assert T.goal[2] == pytest.approx(0.0)
    assert T.progress(T.path[0])[0] == pytest.approx(0.0)
    assert T.progress(T.goal)[0] == pytest.approx(T.length)
    assert T.progress([0.0, 0.0, 0.0])[0] == pytest.approx(T.start_s)


def test_difficulty_scales_obstacles():
    def rise(d):
        T = build_terrain("stairs", d, seed=0)
        return max(p.pos[2] + p.size[2] for p in T.prims)
    assert rise(0.0) < 0.1 < rise(1.0)
    pipe = lambda d: build_terrain("pipe", d, seed=0)        # noqa: E731
    r_easy = pipe(0.0).segments[1][3] - 0.03
    r_hard = pipe(1.0).segments[1][3] - 0.03
    assert r_easy == pytest.approx(0.085) and r_hard == pytest.approx(0.06)
    assert r_hard > R_SNAKE + 0.01                           # the snake still fits
    assert len(pipe(0.0).path) < len(pipe(1.0).path)         # bends when harder
    hf = lambda d: build_terrain("rough", d, seed=0).hfields[0].height   # noqa: E731
    assert hf(0.0) < hf(1.0)


def test_pipe_is_a_closed_tube_around_the_route():
    T = build_terrain("pipe", 1.0, seed=1)
    slats = [p for p in T.prims if p.tag == "pipe"]
    r_in = T.segments[1][3] - 0.03
    # every slat's inner face is r_in from the pipe centre line
    for p in slats:
        inner = p.pos - p.R[:, 2] * p.size[2]
        s, lat = T.progress(inner)
        centre = T.point_at(s) + [0, 0, r_in]
        assert np.linalg.norm(inner - centre) == pytest.approx(r_in, abs=0.03)
    # the bottom slats are flush with the floor
    bottom = [p for p in slats if p.R[2, 2] < -0.99]
    assert bottom and all(abs(p.pos[2] + p.size[2]) < 1e-9 for p in bottom)
    # lateral limit inside the pipe keeps the head in it
    assert T.lateral_limit(T.segments[1][1] + 0.5) < 0.12


def test_stairs_go_up_and_down():
    T = build_terrain("stairs", 0.6, seed=0)
    z = [T.ground_height(x, 0.0) for x in np.arange(0.0, T.goal[0], 0.05)]
    k = int(np.argmax(z))
    assert z[0] == 0.0 and z[-1] == 0.0 and max(z) > 0.15
    assert np.all(np.diff(z[:k + 1]) >= -1e-9) and np.all(np.diff(z[k:]) <= 1e-9)


def test_quaternions():
    for R in (np.eye(3), rot_z(0.7), rot_y(-0.4) @ rot_z(2.5), rot_z(math.pi)):
        w, x, y, z = mat2quat(R)
        Rq = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                       [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                       [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        assert np.allclose(Rq, R, atol=1e-9)


@pytest.mark.parametrize("terrain", ["course", "rough+stairs", "open"])
def test_mjcf_with_terrain(terrain):
    xml, lay = build_mjcf(SnakeConfig(n_modules=3, sensorised=[1]),
                          SceneConfig(terrain=terrain, difficulty=0.8, seed=2))
    root = ET.fromstring(xml)
    hf = {h.get("name"): h for h in root.find("asset").iter("hfield")}
    for g in root.find("worldbody").findall("geom"):
        if g.get("type") == "hfield":
            h = hf[g.get("hfield")]
            assert len(h.get("elevation").split()) == int(h.get("nrow")) * int(h.get("ncol"))
    names = [g.get("name") for g in root.iter("geom") if g.get("name")]
    assert len(names) == len(set(names))
    T = lay.terrain
    assert T is not None and T.name == terrain
    # the route starts behind the whole snake
    assert T.start_s > 3 * SnakeConfig().module.pitch + 0.3


def test_flat_stays_plain():
    _, lay = build_mjcf(SnakeConfig(n_modules=1), SceneConfig(terrain="flat"))
    assert lay.terrain is None
    with pytest.raises(ValueError):
        build_mjcf(SnakeConfig(n_modules=1), SceneConfig(terrain="lava"))
