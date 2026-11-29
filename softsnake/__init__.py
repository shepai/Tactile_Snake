"""softsnake: a modular soft robot snake with optical tactile skin, in MuJoCo."""
from .builder import build_mjcf, skin_geometry, SnakeLayout, ModuleLayout, SkinLayout
from .config import (JointConfig, ModuleConfig, SceneConfig, SkinConfig, SnakeConfig,
                     TactileCameraConfig, default_joints)
from .gaits import PRESETS, SerpenoidGait, preset

__all__ = [
    "build_mjcf", "skin_geometry", "SnakeLayout", "ModuleLayout", "SkinLayout",
    "JointConfig", "ModuleConfig", "SceneConfig", "SkinConfig", "SnakeConfig",
    "TactileCameraConfig", "default_joints", "PRESETS", "SerpenoidGait", "preset",
    "SoftSnake",
]


def __getattr__(name):  # lazy: building XML doesn't need mujoco installed
    if name == "SoftSnake":
        from .sim import SoftSnake
        return SoftSnake
    raise AttributeError(name)
