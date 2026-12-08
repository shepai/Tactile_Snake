"""Pure-numpy layout of one v0.5 continuum module (no MuJoCo needed).

Shared by the MJCF builder, the offline tests and the matplotlib preview,
so the simulated geometry has a single source.

Coordinates
-----------
* ``z``  hardware axial coordinate: 0 at the rear mating face (socket
  bottom), increasing towards the pod. The neighbour's collar occupies
  ``-socket_len .. 0``; this module's collar ends at ``z = pitch``.
* ``bz`` position along the bending body: 0 at the rear ring face, ``L`` at
  the pod's rear face. ``z = ring_len + bz``.
* ``X``  sim x in the module frame (the module's front mating face is
  X = 0 and the module extends to X = -pitch). ``pod_end="front"`` gives
  X = z - pitch; ``pod_end="rear"`` gives X = -z.
* Azimuth ``az`` (deg): 0 = +y, 90 = +z.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import ModuleConfig

# Camera orientations (MuJoCo xyaxes): image up = +z, camera looks along -z_cam.
XYAXES = {+1: "0 -1 0 0 0 1",   # looks along +x
          -1: "0 1 0 0 0 1"}    # looks along -x


def camera_rotation(look: int) -> np.ndarray:
    """Columns = camera x, y, z axes in the module frame, for xyaxes[look]."""
    x = np.array([0.0, -1.0, 0.0]) if look > 0 else np.array([0.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 1.0])
    return np.stack([x, y, np.cross(x, y)], axis=1)


@dataclass
class Station:
    """A rigid body of the module chain."""

    name: str        # "pod", "spacer1".., "ring"
    kind: str        # "pod" | "spacer" | "ring"
    z0: float        # physical extent (rear end)
    z1: float        # physical extent (front end, towards the pod)
    site_z: float    # where the tendon sites / spring ends sit
    frame_x: float   # body frame origin, module frame (= its joint position)


@dataclass
class TileLayout:
    column: np.ndarray       # strip index around the body
    row: np.ndarray          # index along the body, rear to front
    az: np.ndarray           # centroid azimuth [deg]
    bz: np.ndarray           # centroid position along the body [m]
    inner: np.ndarray        # (n, 3) inner tile face centre, module frame
    normal: np.ndarray       # (n, 3) outward normal
    t_circ: np.ndarray       # (n, 3) tangent around the body
    t_axial: np.ndarray      # (n, 3) tangent along the body
    node: np.ndarray         # (n, 3) contact sphere centre
    marker: np.ndarray       # (n, 3) cone tip
    station: np.ndarray      # index (sim order) of the station the tile rides on

    @property
    def n(self) -> int:
        return len(self.az)


class ModuleGeometry:
    def __init__(self, mod: ModuleConfig):
        if mod.pod_end not in ("front", "rear"):
            raise ValueError(f"pod_end must be 'front' or 'rear', not {mod.pod_end!r}")
        self.mod = mod
        self.L = mod.body.length
        self.pitch = mod.pitch
        self.z_body0 = mod.ring_len
        self.z_body1 = mod.ring_len + self.L
        self.z_pod1 = self.z_body1 + mod.pod_len        # front plate face
        self.a = 1.0 if mod.pod_end == "front" else -1.0  # sim x direction of +z

    # ---- coordinate maps -------------------------------------------------
    def X(self, z):
        z = np.asarray(z, dtype=float)
        return z - self.pitch if self.a > 0 else -z

    def Xb(self, bz):
        return self.X(self.z_body0 + np.asarray(bz, dtype=float))

    @property
    def axial(self) -> np.ndarray:
        """Unit vector of increasing z (towards the pod) in the module frame."""
        return np.array([self.a, 0.0, 0.0])

    # ---- body stations -----------------------------------------------------
    def spacer_bz(self) -> np.ndarray:
        b = self.mod.body
        k = np.arange(1, b.n_spacers + 1)
        return k * b.gap + (k - 0.5) * b.spacer_thickness

    def hinge_bz(self) -> np.ndarray:
        """Joint positions along the body: the middle of each gap (rear first)."""
        b = self.mod.body
        k = np.arange(b.n_gaps)
        return k * (b.gap + b.spacer_thickness) + 0.5 * b.gap

    def stations(self) -> List[Station]:
        """Stations in sim (front-to-back) order. Station 0 is the module body."""
        m, b = self.mod, self.mod.body
        hz = self.z_body0 + self.hinge_bz()
        bounds = [-m.socket_len] + list(hz) + [self.pitch]
        names = ["ring"] + [f"spacer{k + 1}" for k in range(b.n_spacers)] + ["pod"]
        kinds = ["ring"] + ["spacer"] * b.n_spacers + ["pod"]
        sites = [self.z_body0] + list(self.z_body0 + self.spacer_bz()) + [self.z_body1]
        st = [Station(n, k, bounds[j], bounds[j + 1], s, 0.0)
              for j, (n, k, s) in enumerate(zip(names, kinds, sites))]
        if self.a > 0:
            st = st[::-1]                 # pod faces the head
        for j, s in enumerate(st):
            if j > 0:                     # frame at the joint shared with the station in front
                s.frame_x = float(max(self.X(s.z0), self.X(s.z1)))
        return st

    def hinge_x(self) -> np.ndarray:
        """Joint positions (module frame x), sim order (joint k sits in station k+1)."""
        return np.array([s.frame_x for s in self.stations()[1:]])

    def station_of_bz(self, bz) -> np.ndarray:
        """Sim-order station index that a body position rides on."""
        bz = np.atleast_1d(np.asarray(bz, dtype=float))
        phys = np.searchsorted(self.hinge_bz(), bz)       # 0 = ring .. n_gaps = pod
        n = self.mod.body.n_gaps
        return phys if self.a < 0 else n - phys

    # ---- tendons -----------------------------------------------------------
    def tendon_yz(self) -> np.ndarray:
        """(4, 2) tendon (y, z) in the cross-section."""
        act = self.mod.actuation
        b = np.radians(act.azimuths_deg)
        return act.radius * np.stack([np.cos(b), np.sin(b)], axis=1)

    def tendon_sites(self) -> np.ndarray:
        """(n_stations, 4, 3) tendon site positions in the module frame, sim order."""
        yz = self.tendon_yz()
        out = []
        for s in self.stations():
            x = float(self.X(s.site_z))
            out.append([[x, y, z] for y, z in yz])
        return np.array(out)

    @property
    def rest_tendon_length(self) -> float:
        return self.L

    # ---- skin ------------------------------------------------------------------
    def r_inner(self, bz):
        sk = self.mod.skin
        return sk.inner_radius + sk.bulge * np.sin(np.pi * np.clip(bz, 0, self.L) / self.L)

    def dr_inner(self, bz):
        sk = self.mod.skin
        return sk.bulge * np.pi / self.L * np.cos(np.pi * np.clip(bz, 0, self.L) / self.L)

    def r_outer(self, bz):
        return self.r_inner(bz) + self.mod.skin.outer_offset

    @property
    def printed_length(self) -> float:
        return self.L + self.mod.skin.printed_extra

    def tile_centroids(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tile centroids of the triangular lattice, as lib.scad's tri_tiles.

        Lattice (printed coordinates, 0 .. L + printed_extra): fold lines
        along the body at az = k * 360/columns, plus the two +-60 deg
        families, all through (az 0, z 0). Vertices on column c sit at
        z = m*S + (c % 2)*S/2. Tiles whose centroid is more than S/4 from
        both ends are kept. Centroids are then scaled onto the mounted body
        (the skin is mounted compressed). Returns column, row, az, bz.
        """
        sk = self.mod.skin
        S, nc, Lp = sk.tile_side, sk.columns, self.printed_length
        if nc % 2:
            raise ValueError("skin.columns must be even")
        dA = 360.0 / nc
        cols, azs, bzs = [], [], []
        for k in range(nc):
            for c, frac in ((k, 1.0 / 3.0), (k + 1, 2.0 / 3.0)):   # edge on column c
                off = (c % 2) * S / 2
                for m in range(-1, int(math.ceil(Lp / S)) + 2):
                    zc = m * S + off + S / 2
                    if S / 4 < zc < Lp - S / 4:
                        cols.append(k)
                        azs.append((k + frac) * dA)
                        bzs.append(zc * self.L / Lp)
        cols, azs, bzs = np.array(cols), np.array(azs), np.array(bzs)
        order = np.lexsort((azs, bzs))
        cols, azs, bzs = cols[order], azs[order], bzs[order]
        _, rows = np.unique(np.round(bzs, 9), return_inverse=True)
        return cols, rows, azs, bzs

    def tiles(self) -> TileLayout:
        sk = self.mod.skin
        col, row, az, bz = self.tile_centroids()
        ph = np.radians(az)
        e_r = np.stack([np.zeros_like(ph), np.cos(ph), np.sin(ph)], axis=1)
        a = self.axial
        dr = self.dr_inner(bz)[:, None]
        n = e_r - dr * a
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        tc = np.stack([np.zeros_like(ph), -np.sin(ph), np.cos(ph)], axis=1)
        ta = np.cross(n, tc)
        ta /= np.linalg.norm(ta, axis=1, keepdims=True)
        x = self.Xb(bz)
        inner = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1) \
            + self.r_inner(bz)[:, None] * e_r
        node = inner + (sk.outer_offset - sk.contact_radius) * n
        tilt = math.radians(sk.marker_tilt_deg)
        d = -math.cos(tilt) * n - math.sin(tilt) * a      # inwards and towards the ring
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        marker = inner + sk.marker_base_offset * n + sk.marker_length * d
        return TileLayout(column=col, row=row, az=az, bz=bz, inner=inner, normal=n,
                          t_circ=tc, t_axial=ta, node=node, marker=marker,
                          station=self.station_of_bz(bz))

    def tile_neighbours(self, tiles: TileLayout) -> List[Tuple[int, int]]:
        """Edge-sharing tile pairs (the folds that join them)."""
        sk = self.mod.skin
        rl = sk.lattice_radius
        u = np.radians(tiles.az) * rl
        z = tiles.bz * self.printed_length / self.L     # back to printed (undistorted) lattice
        period = 2 * math.pi * rl
        pairs = []
        lim = 0.75 * sk.tile_side          # edge neighbours sit at S/sqrt(3)
        for i in range(tiles.n):
            du = np.abs(u - u[i])
            du = np.minimum(du, period - du)
            d = np.hypot(du, z - z[i])
            for j in np.where((d < lim) & (np.arange(tiles.n) > i))[0]:
                pairs.append((i, int(j)))
        return pairs

    # ---- cameras -----------------------------------------------------------------
    def cameras(self) -> Dict[str, Tuple[np.ndarray, int, int]]:
        """name -> (position in module frame, look direction along x (+1/-1),
        sim-order station index)."""
        c = self.mod.camera
        st = self.stations()
        idx = {s.kind: j for j, s in enumerate(st) if s.kind != "spacer"}
        ring_x = float(self.Xb(c.ring_offset))
        pod_x = float(self.Xb(self.L + c.pod_offset))
        return {"ring": (np.array([ring_x, 0.0, 0.0]), int(self.a), idx["ring"]),
                "pod": (np.array([pod_x, 0.0, 0.0]), int(-self.a), idx["pod"])}

    # ---- exterior (rigid parts) ------------------------------------------------------
    def rigid_parts(self):
        """(name, station kind, z0, z1, radius, mass fraction, material).

        material: "petg" for printed frame parts, "tpu" for the skin bands
        (they sit on the seats, flush with the shoulders). Everything is at
        or below the skin, so the skin is always the outermost surface.
        """
        m = self.mod
        zb0, zb1, zp = self.z_body0, self.z_body1, self.z_pod1
        r = m.shoulder_radius
        z_fp0 = zp - m.front_plate_len
        z_sock = self.pitch - m.socket_len            # the next module's socket starts here
        z_cg = z_sock - m.collar_grip_len
        return [
            ("socket", "ring", -m.socket_len, 0.0, m.socket_radius, 0.20, "petg"),
            ("shoulder_rear", "ring", 0.0, m.shoulder_len, r, 0.10, "petg"),
            ("band_rear", "ring", zb0 - m.band_len, zb0, r, 0.70, "tpu"),
            ("band_front", "pod", zb1, zb1 + m.band_len, r, 0.25, "tpu"),
            ("pod", "pod", zb1 + m.band_len, z_fp0, r, 0.50, "petg"),
            ("front_plate", "pod", z_fp0, zp, r, 0.10, "petg"),
            ("hub", "pod", zp, z_cg, m.hub_radius, 0.05, "petg"),
            ("collar", "pod", z_cg, z_sock, m.collar_radius, 0.10, "petg"),
        ]

    def motor_boxes(self):
        """N20 motors in the pod (visual): (centre z, azimuth deg)."""
        zc = self.z_body1 + 0.004 + 0.020
        return [(zc, az - 12.0) for az in self.mod.actuation.azimuths_deg]


def membrane_joint_stiffness(pairs, node_pos, node_station, hinge_x, k):
    """Stiffness that membrane springs crossing each joint add to it.

    Returns (n_joints, 3) for (bend about z, bend about y, slide x), so the
    builder can take it off the skin's joint stiffness and keep the whole
    body calibrated. Joint j sits between stations j and j+1 (sim order).
    """
    out = np.zeros((len(hinge_x), 3))
    axes = np.eye(3)
    for a, b in pairs:
        sa, sb = int(node_station[a]), int(node_station[b])
        if sa == sb:
            continue
        if sa > sb:
            a, b, sa, sb = b, a, sb, sa
        u = node_pos[b] - node_pos[a]
        u /= np.linalg.norm(u)
        for j in range(sa, sb):
            r = node_pos[b] - np.array([hinge_x[j], 0.0, 0.0])
            dz = u @ np.cross(axes[2], r)
            dy = u @ np.cross(axes[1], r)
            out[j] += k * np.array([dz * dz, dy * dy, u[0] * u[0]])
    return out
