"""Serpenoid gait generators (Hirose-style) for the pan/tilt/roll chain.

A gait is any callable ``gait(t, n_modules) -> {joint_type: np.ndarray(n)}``.
Joint types not returned are held at zero, so you can write your own
controllers (CPGs, RL policies...) with the same interface.

The travelling wave runs head -> tail (phase decreases along the body), so
lateral undulation pushes the snake forward (+x) *when it has something to
push against* - pegs, rubble or anisotropic friction. On flat isotropic
ground use sidewinding or rolling.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict

import numpy as np

KINDS = ("lateral", "sidewinding", "rolling", "vertical", "still")


@dataclass
class SerpenoidGait:
    kind: str = "sidewinding"
    pan_amplitude: float = 0.7      # rad
    tilt_amplitude: float = 0.35    # rad
    frequency: float = 0.5          # Hz
    phase_per_module: float = 0.9   # rad between neighbouring modules
    pan_offset: float = 0.0         # constant bend -> turning
    roll_offset: float = 0.0        # twist every module (e.g. to aim sensors)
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
        return {"pan": s * pan + self.pan_offset,
                "tilt": s * tilt,
                "roll": np.full(n, self.roll_offset)}


PRESETS = {
    "lateral": SerpenoidGait("lateral", pan_amplitude=0.8, frequency=0.6,
                             phase_per_module=0.9),
    "sidewinding": SerpenoidGait("sidewinding", pan_amplitude=0.6,
                                 tilt_amplitude=0.3, frequency=0.5,
                                 phase_per_module=0.8),
    "rolling": SerpenoidGait("rolling", pan_amplitude=0.25, tilt_amplitude=0.25,
                             frequency=0.4),
    "vertical": SerpenoidGait("vertical", tilt_amplitude=0.35, frequency=0.6,
                              phase_per_module=1.0),
    "still": SerpenoidGait("still"),
}


def preset(name: str, **overrides) -> SerpenoidGait:
    return replace(PRESETS[name], **overrides)
