"""softsnake: a modular tendon-driven continuum snake with an optical tactile
skin, simulated in MuJoCo. Defaults match the physical v0.5 module."""
from .builder import build_mjcf, SnakeLayout, ModuleLayout, SkinLayout
from .config import (MATERIALS, ActuationConfig, BodyConfig, ModuleConfig, SceneConfig,
                     SkinConfig, SnakeConfig, SpringConfig, TactileCameraConfig)
from .gaits import PRESETS, SerpenoidGait, preset
from .geometry import ModuleGeometry
from .kinematics import TendonKinematics
from .terrain import SEGMENTS, TERRAINS, Terrain, build_terrain

__all__ = [
    "build_mjcf", "SnakeLayout", "ModuleLayout", "SkinLayout",
    "MATERIALS", "ActuationConfig", "BodyConfig", "ModuleConfig", "SceneConfig",
    "SkinConfig", "SnakeConfig", "SpringConfig", "TactileCameraConfig",
    "PRESETS", "SerpenoidGait", "preset", "ModuleGeometry", "TendonKinematics",
    "SEGMENTS", "TERRAINS", "Terrain", "build_terrain",
    "SoftSnake",
]


def __getattr__(name):  # lazy: building XML doesn't need mujoco installed
    if name == "SoftSnake":
        from .sim import SoftSnake
        return SoftSnake
    raise AttributeError(name)
