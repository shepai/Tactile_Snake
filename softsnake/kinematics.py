"""Tendon kinematics, statics and the N20 motor model (pure numpy).

Bend commands use the module's own frame:

* ``pan``  total bend about z over the body [rad] (lateral; same sign as
  the old pan servo: + turns the part behind towards -y)
* ``tilt`` total bend about y [rad] (vertical; + lifts the part behind)
* ``comp`` how much shorter the body's centre line is [m] (>= 0)

Constant-curvature tendon lengths (linear in the command):

    L_i = L0 - comp + R_t * (cos(b_i) * pan - sin(b_i) * tilt)

which is the design formula L_i = (L0 - c) - theta * R_t * cos(phi - b_i)
with theta * (cos phi, sin phi) = (-pan, tilt).

Spool angle (= motor encoder, rad, + reels the tendon in) is zero at the
straight, pre-tensioned rest pose:

    spool_i = (L0 - L_i) / r_spool

On the real robot, zero the encoders after pre-tensioning at the straight
pose. ``tools/continuum.motor_angles`` includes the 0.3 mm pretension, so
it reads ``degrees(pretension_len / r_spool)`` (about 4.9 deg) higher.
"""
from __future__ import annotations

import math

import numpy as np

from .config import ActuationConfig, ModuleConfig


class TendonKinematics:
    def __init__(self, mod: ModuleConfig):
        a = mod.actuation
        self.mod = mod
        self.beta = np.radians(np.asarray(a.azimuths_deg, dtype=float))
        self.R = a.radius
        self.r = a.spool_radius
        self.L0 = mod.body.length
        self.theta_max = math.radians(a.max_bend_deg)            # at full length
        self.theta_hi = max(self.theta_max, math.radians(a.max_bend_shortened_deg))
        self.c_for_hi = a.shortening_for_max_bend
        self.c_max = a.max_compression
        self.pretension = mod.pretension
        self.pre_len = self.pretension / a.cable_stiffness
        # spool angle limits (+10% margin)
        self.spool_max_in = 1.1 * (self.R * self.theta_hi + self.c_max) / self.r
        self.spool_max_out = 1.1 * (self.R * self.theta_hi) / self.r
        # L - L0 = A @ [pan, tilt, comp]
        self.A = np.stack([self.R * np.cos(self.beta), -self.R * np.sin(self.beta),
                           -np.ones_like(self.beta)], axis=1)
        self._A_pinv = np.linalg.pinv(self.A)

    @property
    def n_tendons(self) -> int:
        return len(self.beta)

    # ---- command shaping ------------------------------------------------
    def bend_limit(self, comp):
        """Allowed bend [rad] at a given shortening: max_bend at full length,
        growing linearly to max_bend_shortened at shortening_for_max_bend."""
        c = np.clip(np.asarray(comp, dtype=float), 0.0, None)
        f = np.clip(c / max(self.c_for_hi, 1e-12), 0.0, 1.0)
        return self.theta_max + f * (self.theta_hi - self.theta_max)

    def clamp_bend(self, pan, tilt, comp):
        """Limit comp to [0, max_compression] and the bend (as a cone) to bend_limit(comp)."""
        pan, tilt = np.asarray(pan, dtype=float), np.asarray(tilt, dtype=float)
        comp = np.clip(np.asarray(comp, dtype=float), 0.0, self.c_max)
        lim = self.bend_limit(comp)
        th = np.hypot(pan, tilt)
        s = np.where(th > lim, lim / np.maximum(th, 1e-12), 1.0)
        return pan * s, tilt * s, comp

    # ---- maps -----------------------------------------------------------------
    def lengths(self, pan, tilt, comp) -> np.ndarray:
        """Tendon lengths (..., 4)."""
        q = np.stack(np.broadcast_arrays(np.asarray(pan, float), np.asarray(tilt, float),
                                         np.asarray(comp, float)), axis=-1)
        return self.L0 + q @ self.A.T

    def spool_from_bend(self, pan, tilt, comp) -> np.ndarray:
        return (self.L0 - self.lengths(pan, tilt, comp)) / self.r

    def bend_from_lengths(self, L) -> np.ndarray:
        """Least-squares (pan, tilt, comp) from 4 tendon lengths, (..., 3)."""
        return (np.asarray(L, dtype=float) - self.L0) @ self._A_pinv.T

    def bend_from_spool(self, spool) -> np.ndarray:
        return self.bend_from_lengths(self.L0 - self.r * np.asarray(spool, dtype=float))

    def clip_spool(self, spool) -> np.ndarray:
        return np.clip(spool, -self.spool_max_out, self.spool_max_in)

    # ---- actuator command (tendon length target incl. pretension) ---------------
    def ctrl_from_spool(self, spool) -> np.ndarray:
        return self.L0 - self.pre_len - self.r * np.asarray(spool, dtype=float)

    def ctrlrange(self):
        lo = self.ctrl_from_spool(self.spool_max_in)
        hi = self.ctrl_from_spool(-self.spool_max_out)
        return float(lo), float(hi)

    # ---- statics (design checks) ----------------------------------------------------
    def skin_relative_stiffness(self) -> float:
        """Skin bending stiffness relative to the v0.4 95A print."""
        from .config import V04_95A
        return self.mod.skin_bend_stiffness / V04_95A["skin_bend"]

    def spring_bend_stiffness(self, phi=None) -> float:
        """Whole-body bending stiffness of the spring columns [Nm/rad]."""
        sp = self.mod.springs
        phi = self.beta[0] if phi is None else phi
        per_gap = sp.stiffness * self.R ** 2 * np.sum(np.cos(self.beta - phi) ** 2)
        return float(per_gap / self.mod.body.n_gaps)

    def body_bend_stiffness(self) -> float:
        """Skin + springs, whole body [Nm/rad]."""
        return self.mod.skin_bend_stiffness + self.spring_bend_stiffness()

    def single_tendon_pull(self, theta) -> np.ndarray:
        """Tendon tension to hold a bend of theta (rad) towards one tendon,
        the way the design table quotes it (springs included) [N]."""
        return self.pretension + self.body_bend_stiffness() * np.asarray(theta) / self.R


# --------------------------------------------------------------------------
def slew_spools(cur, tgt, tension, dt: float, act: ActuationConfig) -> np.ndarray:
    """Advance motor (spool) angles towards their targets at motor speed.

    Reeling in fights the tendon tension, so with ``load_slows_motor`` the
    speed falls linearly to zero at stall torque. Paying out is limited to
    the no-load speed (the worm doesn't back-drive).
    """
    cur = np.asarray(cur, dtype=float)
    tgt = np.asarray(tgt, dtype=float)
    if not act.speed_limit:
        return tgt.copy()
    w0 = act.motor_rpm * 2 * math.pi / 60.0
    if act.load_slows_motor:
        frac = np.clip(1.0 - np.asarray(tension) * act.spool_radius / act.stall_torque, 0.0, 1.0)
    else:
        frac = 1.0
    return cur + np.clip(tgt - cur, -w0 * dt, w0 * frac * dt)
