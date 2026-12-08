"""Quasi-static bend check for one module (numpy + scipy, no MuJoCo).

Minimises the energy of the same model the MJCF uses: skin joint springs,
the 16 preloaded compression springs, and four one-sided cables pulled to
the motor command. Prints the bend you actually get for a command, and the
tendon tensions against the motor rating. Use it to choose spring preload,
TPU hardness or gearbox before printing.

    python examples/bend_statics.py
    python examples/bend_statics.py --material tpu70a
    python examples/bend_statics.py --comp 0.005      # bend with 5 mm shortening
"""
import argparse
import math

import numpy as np
from scipy.optimize import minimize

from softsnake import ModuleConfig
from softsnake.builder import _ModuleTemplate


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class ModuleStatics:
    def __init__(self, mod: ModuleConfig):
        self.T = T = _ModuleTemplate(mod)
        self.mod = mod
        self.ng = mod.body.n_gaps
        self.rest = np.abs(np.diff(T.sites[:, 0, 0])) + np.array(T.spring_preload_sim)
        self.ref = T.comp_springref       # skin printed long, mounted compressed

    def sites(self, q):
        T, q = self.T, q.reshape(self.ng, 3)
        R, p, pts = np.eye(3), np.zeros(3), []
        for j in range(len(T.stations)):
            if j > 0:
                p = p + R @ np.array([T.frame_x[j] - T.frame_x[j - 1], 0, 0])
                R = R @ Rz(q[j - 1, 0]) @ Ry(q[j - 1, 1])
                p = p + R @ np.array([q[j - 1, 2], 0, 0])
            pts.append([p + R @ (T.sites[j, k] - [T.frame_x[j], 0, 0]) for k in range(4)])
        return np.array(pts)

    def energy(self, q, ctrl):
        T, act, sp = self.T, self.mod.actuation, self.mod.springs
        seg = np.linalg.norm(np.diff(self.sites(q), axis=0), axis=2)
        qq = q.reshape(self.ng, 3)
        E = 0.5 * np.sum(T.k_pan * qq[:, 0] ** 2 + T.k_tilt * qq[:, 1] ** 2
                         + T.k_comp * (qq[:, 2] - self.ref) ** 2)
        E += 0.5 * sp.stiffness * np.sum((seg - self.rest[:, None]) ** 2)
        stretch = np.clip(seg.sum(0) - ctrl, 0.0, None)        # cables only pull
        return E + 0.5 * act.cable_stiffness * np.sum(stretch ** 2), act.cable_stiffness * stretch

    def solve(self, pan, tilt, comp):
        kin = self.T.kin
        ctrl = kin.ctrl_from_spool(kin.spool_from_bend(pan, tilt, comp))
        r = minimize(lambda q: self.energy(q, ctrl)[0], np.zeros(self.ng * 3), method="BFGS",
                     options=dict(gtol=1e-10))
        q = r.x.reshape(self.ng, 3)
        return q.sum(0), self.energy(r.x, ctrl)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", default="tpu85a")
    ap.add_argument("--preload", type=float, default=None, help="spring preload [m]")
    ap.add_argument("--az", type=float, default=45.0, help="bend direction [deg]")
    ap.add_argument("--comp", type=float, default=0.0, help="commanded shortening [m]")
    a = ap.parse_args()
    mod = ModuleConfig(material=a.material)
    if a.preload is not None:
        mod.springs.preload = a.preload
    st = ModuleStatics(mod)
    rated = mod.actuation.rated_pull
    pre = ", ".join(f"{1000 * p:.1f}" for p in mod.spring_preloads())
    print(f"{a.material}, spring preload {pre} mm, pretension {mod.pretension:.1f} N, "
          f"bend towards az {a.az:.0f} deg, shortening {1000 * a.comp:.0f} mm, rated pull {rated:.0f} N")
    for th in (5, 10, 15, 20, 24, 30):
        t, az = math.radians(th), math.radians(a.az)
        # bending towards azimuth az shortens the tendon there: pan = -t cos az, tilt = t sin az
        got, ten = st.solve(-t * math.cos(az), t * math.sin(az), a.comp)
        flag = "  <-- over rated" if ten.max() > rated else ""
        print(f"  cmd {th:4.1f} deg -> got {math.degrees(math.hypot(got[0], got[1])):5.1f} deg, "
              f"body {1000 * got[2]:4.1f} mm shorter, tensions {np.round(ten, 1)} N{flag}")


if __name__ == "__main__":
    main()
