"""Procedural terrains and obstacle courses (pure numpy, no MuJoCo needed).

Every terrain is a chain of *segments* laid out along +x in front of the
snake's spawn line (the snake starts at x <= 0, facing +x). A segment adds
static world geoms (boxes, cylinders) and heightfields, plus the centre line
of the route through it. The route gives the RL task its progress measure
and goal.

Segments (each scales with ``difficulty`` in [0, 1]):

    flat         plain floor
    surfaces     patches of different friction: ice, smooth, rubber, carpet
    rough        smoothed-noise heightfield, 1 cm (easy) to 6 cm (hard) bumps
    slope        a ramp up (5 to 20 deg) onto a plateau, and down again
    stairs       2 to 5 steps up (3 cm to 12 cm rise) onto a landing, and down
    pipe_field   pipes lying across the route to climb over, and posts to weave
                 between
    pipe         a pipe to crawl through: straight when easy, then an S-jog
                 with elbows up to 90 deg. Inner diameter goes from 170 mm
                 (easy) down to 120 mm (hard); the snake is 87.6 mm across
    course       flat > surfaces > rough > pipe_field > stairs > pipe > slope

``build_terrain(name, difficulty, seed, snake_radius)`` returns a ``Terrain``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

COLOURS = {
    "concrete": ".55 .56 .58 1", "step": ".62 .6 .56 1", "pipe": ".42 .5 .58 1",
    "pipe_in": ".5 .52 .5 .55", "post": ".7 .55 .3 1", "ramp": ".55 .5 .45 1",
    "ice": ".75 .9 1 1", "smooth": ".8 .8 .82 1", "rubber": ".2 .2 .22 1",
    "carpet": ".5 .25 .25 1", "goal": ".2 .9 .3 .35",
}
SURFACES = {  # name -> sliding friction
    "ice": 0.05, "smooth": 0.25, "carpet": 1.2, "rubber": 1.5,
}


def lerp(a, b, t):
    return a + (b - a) * float(np.clip(t, 0.0, 1.0))


def mat2quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


@dataclass
class Prim:
    """One static world geom."""

    kind: str                       # "box" | "cylinder" | "sphere"
    pos: np.ndarray
    size: Tuple[float, ...]         # MuJoCo half-sizes (box: 3, cylinder: r, half-length)
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    colour: str = "concrete"
    friction: Optional[float] = None
    collide: bool = True
    tag: str = ""

    @property
    def quat(self) -> np.ndarray:
        return mat2quat(self.R)


@dataclass
class HField:
    """Heightfield: ``data`` (nrow, ncol) in [0, 1] times ``height`` on top of
    ``pos[2]``. Rows run along y, columns along x (MuJoCo's layout)."""

    pos: np.ndarray
    half_x: float
    half_y: float
    height: float
    data: np.ndarray
    base: float = 0.05

    def z_at(self, x, y):
        nr, nc = self.data.shape
        u = (np.asarray(x) - (self.pos[0] - self.half_x)) / (2 * self.half_x) * (nc - 1)
        v = (np.asarray(y) - (self.pos[1] - self.half_y)) / (2 * self.half_y) * (nr - 1)
        i = np.clip(np.round(v).astype(int), 0, nr - 1)
        j = np.clip(np.round(u).astype(int), 0, nc - 1)
        return self.pos[2] + self.height * self.data[i, j]


@dataclass
class Terrain:
    name: str
    difficulty: float
    prims: List[Prim] = field(default_factory=list)
    hfields: List[HField] = field(default_factory=list)
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # route waypoints
    # (name, s0, s1, max lateral distance of the head from the route)
    segments: List[Tuple[str, float, float, float]] = field(default_factory=list)
    goal_radius: float = 0.25
    start_s: float = 0.0          # arc length of the spawn line (x = 0)
    _limit: Optional[float] = None

    @property
    def goal(self) -> np.ndarray:
        return self.path[-1]

    @property
    def length(self) -> float:
        return float(self._cum[-1])

    @property
    def _cum(self) -> np.ndarray:
        d = np.linalg.norm(np.diff(self.path[:, :2], axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(d)])

    def progress(self, p) -> Tuple[float, float]:
        """(arc length along the route, lateral distance from it) of point p,
        measured in the ground plane."""
        p = np.asarray(p, dtype=float)[:2]
        P = self.path[:, :2]
        a, b = P[:-1], P[1:]
        ab = b - a
        L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / L2, 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(q - p, axis=1)
        k = int(np.argmin(d))
        cum = self._cum
        return float(cum[k] + t[k] * math.sqrt(L2[k])), float(d[k])

    def point_at(self, s: float) -> np.ndarray:
        """Route point (3D) at arc length s (clamped)."""
        cum = self._cum
        s = float(np.clip(s, 0.0, cum[-1]))
        k = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(cum) - 2))
        seg = cum[k + 1] - cum[k]
        t = 0.0 if seg <= 0 else (s - cum[k]) / seg
        return self.path[k] + t * (self.path[k + 1] - self.path[k])

    def segment_at(self, s: float) -> str:
        return self._seg(s)[0]

    def lateral_limit(self, s: float) -> float:
        return self._seg(s)[3]

    def _seg(self, s):
        for seg in self.segments:
            if seg[1] <= s < seg[2]:
                return seg
        return self.segments[-1] if self.segments else (self.name, 0.0, self.length, 1e9)

    def ground_height(self, x, y) -> float:
        """Rough ground height under (x, y): top of boxes and heightfields
        (pipes and posts ignored). For spawn checks and previews."""
        z = 0.0
        for h in self.hfields:
            if abs(x - h.pos[0]) <= h.half_x and abs(y - h.pos[1]) <= h.half_y:
                z = max(z, float(h.z_at(x, y)))
        for p in self.prims:
            if p.kind != "box" or p.tag not in ("step", "ramp", "plateau", "surface"):
                continue
            local = p.R.T @ (np.array([x, y, 0.0]) - p.pos)
            if abs(local[0]) <= p.size[0] and abs(local[1]) <= p.size[1]:
                top = p.pos + p.R @ np.array([local[0], local[1], p.size[2]])
                z = max(z, float(top[2]))
        return z


# --------------------------------------------------------------------------
# Segment generators. Each gets (terrain, origin (x, y, z), difficulty, rng,
# snake_radius, width) and returns the exit point. They append prims,
# hfields and route waypoints (excluding the origin) to the terrain.
# --------------------------------------------------------------------------
def seg_flat(T, o, d, rng, r_s, w, length=1.0):
    e = o + [length, 0, 0]
    T.path = np.vstack([T.path, e])
    return e


def seg_surfaces(T, o, d, rng, r_s, w, length=3.0):
    others = [n for n in SURFACES if n != "ice"]
    pool = []
    x = o[0]
    end = o[0] + length
    p_ice = lerp(0.15, 0.45, d)
    while x < end - 1e-6:
        L = min(rng.uniform(0.4, 0.8), end - x)
        if not pool:
            pool = [others[i] for i in rng.permutation(len(others))]
        kind = "ice" if rng.random() < p_ice else pool.pop()
        T.prims.append(Prim("box", np.array([x + L / 2, o[1], o[2] + 0.0005]),
                            (L / 2, w / 2, 0.0005), colour=kind, friction=SURFACES[kind],
                            tag="surface"))
        x += L
    e = o + [length, 0, 0]
    T.path = np.vstack([T.path, e])
    return e


def smooth_noise(rng, nr, nc, sigma_cells):
    z = rng.standard_normal((nr, nc))
    # separable gaussian blur by FFT (periodic edges are fine here)
    fy = np.fft.fftfreq(nr)[:, None]
    fx = np.fft.fftfreq(nc)[None, :]
    g = np.exp(-2 * (math.pi * sigma_cells) ** 2 * (fx ** 2 + fy ** 2))
    z = np.real(np.fft.ifft2(np.fft.fft2(z) * g))
    z -= z.min()
    return z / max(z.max(), 1e-12)


def seg_rough(T, o, d, rng, r_s, w, length=3.0, res=0.02):
    amp = lerp(0.01, 0.06, d)
    scale = lerp(0.25, 0.12, d)                 # bump size [m]
    nc, nr = int(round(length / res)) + 1, int(round(w / res)) + 1
    z = smooth_noise(rng, nr, nc, scale / res / 2)
    # fade to zero at the entry and exit so the route joins the floor
    x = np.linspace(0, length, nc)
    ramp = np.clip(np.minimum(x, length - x) / 0.3, 0, 1)
    z = z * ramp[None, :]
    T.hfields.append(HField(np.array([o[0] + length / 2, o[1], o[2]]), length / 2, w / 2,
                            amp, z))
    e = o + [length, 0, 0]
    T.path = np.vstack([T.path, e])
    return e


def seg_slope(T, o, d, rng, r_s, w, plateau=0.8, down=True, thick=0.04):
    ang = math.radians(lerp(5.0, 20.0, d))
    rise = lerp(0.08, 0.25, d)
    run = rise / math.tan(ang)
    pts = []

    def ramp(x0, z0, x1, z1, tag="ramp"):
        L = math.hypot(x1 - x0, z1 - z0)
        a = math.atan2(z1 - z0, x1 - x0)
        R = rot_y(-a)
        n = R @ np.array([0, 0, 1.0])
        c = np.array([(x0 + x1) / 2, o[1], (z0 + z1) / 2]) - n * thick / 2
        T.prims.append(Prim("box", c, (L / 2, w / 2, thick / 2), R=R, colour="ramp", tag=tag))

    ramp(o[0], o[2], o[0] + run, o[2] + rise)
    top = o[2] + rise
    x = o[0] + run
    T.prims.append(Prim("box", np.array([x + plateau / 2, o[1], (o[2] + top) / 2 - 0.0]),
                        (plateau / 2, w / 2, (top - o[2]) / 2), colour="ramp", tag="plateau"))
    pts += [[x, o[1], top], [x + plateau, o[1], top]]
    x += plateau
    if down:
        ramp(x, top, x + run, o[2])
        x += run
    pts.append([x, o[1], o[2] if down else top])
    T.path = np.vstack([T.path, pts])
    return np.array(pts[-1], dtype=float)


def seg_stairs(T, o, d, rng, r_s, w, landing=1.0, down=True):
    """Up n steps onto a landing, then (by default) down again."""
    n = int(round(lerp(2, 5, d)))
    rise = lerp(0.03, 0.12, d) * rng.uniform(0.9, 1.1)
    run = lerp(0.30, 0.22, d)
    pts = []
    x = o[0]

    def step(x0, L, top):
        T.prims.append(Prim("box", np.array([x0 + L / 2, o[1], (o[2] + top) / 2]),
                            (L / 2, w / 2, (top - o[2]) / 2), colour="step", tag="step"))
        pts.append([x0, o[1], top])

    for i in range(1, n):                      # up
        step(x, run, o[2] + i * rise)
        x += run
    step(x, landing, o[2] + n * rise)          # landing
    x += landing
    pts.append([x, o[1], o[2] + n * rise])
    if down:
        for i in range(n - 1, 0, -1):
            step(x, run, o[2] + i * rise)
            x += run
        pts.append([x, o[1], o[2]])
    T.path = np.vstack([T.path, pts])
    return np.array(pts[-1], dtype=float)


def seg_pipe_field(T, o, d, rng, r_s, w, length=3.0):
    # pipes lying across the route
    x = o[0] + 0.4
    n_cross = 0
    while x < o[0] + length - 0.4:
        r = lerp(0.02, 0.07, d) * rng.uniform(0.8, 1.2)
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])        # cylinder axis -> y
        T.prims.append(Prim("cylinder", np.array([x, o[1], o[2] + r]), (r, w / 2), R=R,
                            colour="pipe", tag="cross_pipe"))
        n_cross += 1
        x += rng.uniform(0.7, 1.1)
    # posts to weave between (keep a lane at least 2.5 snake diameters wide)
    n_posts = int(round(lerp(3, 12, d)))
    gap = 5 * r_s
    placed = []
    for _ in range(200):
        if len(placed) >= n_posts:
            break
        px = rng.uniform(o[0] + 0.3, o[0] + length - 0.3)
        py = rng.uniform(o[1] - w / 2 + 0.1, o[1] + w / 2 - 0.1)
        pr = rng.uniform(0.03, 0.06)
        if any(math.hypot(px - qx, py - qy) < pr + qr + gap for qx, qy, qr in placed):
            continue
        if any(abs(px - p.pos[0]) < p.size[0] + pr + 0.1 for p in T.prims
               if p.tag == "cross_pipe"):
            continue
        placed.append((px, py, pr))
        T.prims.append(Prim("cylinder", np.array([px, py, o[2] + 0.2]), (pr, 0.2),
                            colour="post", tag="post"))
    e = o + [length, 0, 0]
    T.path = np.vstack([T.path, e])
    return e


def _pipe_section(T, c0, u, L, r_in, n_slats, wall=0.006, overlap=1.06, tag="pipe"):
    """Straight pipe section of length L along unit u starting at centre c0,
    built from n_slats flat boxes around the circumference."""
    u = u / np.linalg.norm(u)
    a = np.cross([0, 0, 1.0], u)
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-9 else np.array([0, 1.0, 0])
    b = np.cross(u, a)
    half_w = r_in * math.tan(math.pi / n_slats) * overlap
    for k in range(n_slats):
        th = 2 * math.pi * k / n_slats          # one slat flat on the bottom
        radial = math.cos(th) * a + math.sin(th) * b
        tang = np.cross(radial, u)
        R = np.stack([u, tang, radial], axis=1)
        c = c0 + u * (L / 2) + radial * (r_in + wall / 2)
        T.prims.append(Prim("box", c, (L / 2, half_w, wall / 2), R=R, colour="pipe_in",
                            tag=tag))


def seg_pipe(T, o, d, rng, r_s, w, lead=1.2, tail=1.2, n_slats=16):
    r_in = lerp(0.085, 0.06, d)                 # ID 170 -> 120 mm
    bend = math.radians(lerp(0.0, 90.0, d))     # S-jog elbows
    Rb = 0.30                                    # elbow centre-line radius
    c = np.array([o[0], o[1], o[2] + r_in])      # pipe centre line
    heading = 0.0
    pts = []
    T._limit = r_in + 0.03            # head must stay inside the pipe

    def straight(c, heading, L):
        u = np.array([math.cos(heading), math.sin(heading), 0.0])
        _pipe_section(T, c, u, L, r_in, n_slats)
        c = c + u * L
        pts.append([c[0], c[1], o[2]])
        return c

    def elbow(c, heading, turn):
        steps = max(1, int(math.ceil(abs(turn) / math.radians(15))))
        dth = turn / steps
        for _ in range(steps):
            # chord of the arc, slightly lengthened to close the outer gaps
            chord = 2 * Rb * math.sin(abs(dth) / 2)
            h = heading + dth / 2
            u = np.array([math.cos(h), math.sin(h), 0.0])
            _pipe_section(T, c - u * 0.01, u, chord + 0.02 + r_in * abs(dth), r_in, n_slats)
            c = c + u * chord
            heading += dth
            pts.append([c[0], c[1], o[2]])
        return c, heading

    c = straight(c, heading, lead)
    if bend > 1e-3:
        sign = 1 if rng.random() < 0.5 else -1
        c, heading = elbow(c, heading, sign * bend)
        c = straight(c, heading, lerp(0.4, 0.8, d))
        c, heading = elbow(c, heading, -sign * bend)
    c = straight(c, heading, tail)
    T.path = np.vstack([T.path, pts])
    return np.array([c[0], c[1], o[2]])


SEGMENTS: Dict[str, Callable] = {
    "flat": seg_flat, "surfaces": seg_surfaces, "rough": seg_rough, "slope": seg_slope,
    "stairs": seg_stairs, "pipe_field": seg_pipe_field, "pipe": seg_pipe,
}

TERRAINS: Dict[str, Sequence[str]] = {
    "surfaces": ("surfaces",),
    "rough": ("rough",),
    "slope": ("slope",),
    "stairs": ("stairs",),
    "pipe_field": ("pipe_field",),
    "pipe": ("pipe",),
    "course": ("surfaces", "rough", "pipe_field", "stairs", "pipe", "slope"),
    "open": ("flat",),
}


def build_terrain(name: str, difficulty: float = 0.5, seed: int = 0,
                  snake_radius: float = 0.044, width: float = 1.4,
                  start_x: float = 0.3, run_out: float = 1.0,
                  behind: float = 2.0) -> Terrain:
    """Lay out terrain ``name`` (a key of TERRAINS, or a '+'-joined list of
    segment names, e.g. "rough+stairs+pipe") in front of the spawn line.
    The route starts ``behind`` metres behind the spawn line (set it to at
    least the snake's length) so progress counts from the first step."""
    if name in TERRAINS:
        segs = list(TERRAINS[name])
    else:
        segs = name.split("+")
        bad = [s for s in segs if s not in SEGMENTS]
        if bad:
            raise ValueError(f"unknown terrain/segment {bad}; terrains {sorted(TERRAINS)}, "
                             f"segments {sorted(SEGMENTS)}")
    rng = np.random.default_rng(seed)
    T = Terrain(name=name, difficulty=float(np.clip(difficulty, 0, 1)))
    free = width / 2 + 0.25                     # off the side of the route
    o = np.array([-behind, 0.0, 0.0])
    T.path = o[None, :].copy()
    o = seg_flat(T, o, difficulty, rng, snake_radius, width, length=behind)
    T.start_s = T.length
    o = seg_flat(T, o, difficulty, rng, snake_radius, width, length=start_x)
    T.segments.append(("start", 0.0, T.length, 1e9))
    s_prev = T.length
    for s in segs:
        T._limit = None
        o = SEGMENTS[s](T, o, difficulty, rng, snake_radius, width)
        T.segments.append((s, s_prev, T.length, T._limit or free))
        s_prev = T.length
        o = seg_flat(T, o, difficulty, rng, snake_radius, width, length=0.3)
    o = seg_flat(T, o, difficulty, rng, snake_radius, width, length=run_out)
    T.segments.append(("finish", s_prev, T.length + 1e-6, free))
    # drop repeated waypoints
    keep = np.concatenate([[True], np.linalg.norm(np.diff(T.path, axis=0), axis=1) > 1e-9])
    T.path = T.path[keep]
    return T
