"""Serpenoid gait generators (Hirose-style) for the continuum module chain.

A gait is any callable ``gait(t, n_modules) -> {"pan", "tilt", "comp"}``
returning per-module arrays: pan/tilt are whole-module bends [rad], comp is
how far each body is pulled shorter [m]. Keys not returned are held at
zero, so you can write your own controllers (CPGs, RL policies...) with the
same interface. The v0.5 module has no roll joint.

The travelling wave runs head -> tail (phase decreases along the body), so
lateral undulation pushes the snake forward (+x) *when it has something to
push against* - pegs, rubble or anisotropic friction. On flat isotropic
ground use sidewinding, rolling or rectilinear.

Limits from the hardware (defaults):
* bend per module <= 24 deg (0.42 rad) at full length, 30 deg when 5 mm shorter;
* bend rate <= about 1.2 rad/s: an N20 1:300 at 100 rpm on an r 3.5 mm
  spool moves a tendon about 37 mm/s, and R_t = 31.5 mm. Under load it is
  slower. Keep 2*pi*f*amplitude well below that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict

import numpy as np

KINDS = ("lateral", "sidewinding", "rolling", "vertical", "rectilinear", "still")


@dataclass
class SerpenoidGait:
    kind: str = "sidewinding"
    pan_amplitude: float = 0.35     # rad, whole-module bend
    tilt_amplitude: float = 0.2     # rad
    comp_amplitude: float = 0.006   # m, peak shortening (rectilinear)
    frequency: float = 0.3          # Hz
    phase_per_module: float = 0.9   # rad between neighbouring modules
    pan_offset: float = 0.0         # constant bend -> turning
    ramp_time: float = 1.0          # fade amplitudes in from t=0

    def __call__(self, t: float, n: int) -> Dict[str, np.ndarray]:
        if self.kind not in KINDS:
            raise ValueError(f"unknown gait {self.kind!r}; options {KINDS}")
        i = np.arange(n)
        w = 2.0 * math.pi * self.frequency
        s = 1.0 if self.ramp_time <= 0 else min(1.0, t / self.ramp_time)
        ph = w * t - i * self.phase_per_module
        pan = np.zeros(n)
        tilt = np.zeros(n)
        comp = np.zeros(n)
        if self.kind == "lateral":
            pan = self.pan_amplitude * np.sin(ph)
        elif self.kind == "sidewinding":
            pan = self.pan_amplitude * np.sin(ph)
            tilt = self.tilt_amplitude * np.sin(ph + math.pi / 2)
        elif self.kind == "rolling":
            # whole body bent into an arc whose bend direction rotates
            pan = self.pan_amplitude * np.sin(w * t) * np.ones(n)
            tilt = self.tilt_amplitude * np.cos(w * t) * np.ones(n)
        elif self.kind == "vertical":
            tilt = self.tilt_amplitude * np.sin(ph)
        elif self.kind == "rectilinear":
            # peristaltic wave of shortening, like an earthworm
            comp = self.comp_amplitude * 0.5 * (1.0 + np.sin(ph))
        return {"pan": s * pan + self.pan_offset, "tilt": s * tilt, "comp": s * comp}


PRESETS = {
    "lateral": SerpenoidGait("lateral", pan_amplitude=0.4, frequency=0.3,
                             phase_per_module=0.9),
    "sidewinding": SerpenoidGait("sidewinding", pan_amplitude=0.35,
                                 tilt_amplitude=0.2, frequency=0.3,
                                 phase_per_module=0.8),
    "rolling": SerpenoidGait("rolling", pan_amplitude=0.25, tilt_amplitude=0.25,
                             frequency=0.3),
    "vertical": SerpenoidGait("vertical", tilt_amplitude=0.3, frequency=0.3,
                              phase_per_module=1.0),
    "rectilinear": SerpenoidGait("rectilinear", comp_amplitude=0.008, frequency=0.4,
                                 phase_per_module=1.2),
    "still": SerpenoidGait("still"),
}


def preset(name: str, **overrides) -> SerpenoidGait:
    return replace(PRESETS[name], **overrides)
