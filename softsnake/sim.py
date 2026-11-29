"""High-level simulator wrapper."""
from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional, Union

import numpy as np

from .builder import build_mjcf
from .config import SceneConfig, SnakeConfig
from .tactile import TactileModule

Targets = Union[np.ndarray, Mapping[str, np.ndarray]]


class SoftSnake:
    """Build, compile and drive the modular soft tactile snake.

    >>> snake = SoftSnake(SnakeConfig(n_modules=6), SceneConfig(terrain="pegs"))
    >>> snake.run_gait(preset("lateral"), duration=5.0)
    >>> snake.tactile[2].marker_image(snake.data)
    """

    def __init__(self, config: Optional[SnakeConfig] = None,
                 scene: Optional[SceneConfig] = None):
        import mujoco
        self._mj = mujoco
        self.config = config or SnakeConfig()
        self.scene = scene or SceneConfig()
        self.xml, self.layout = build_mjcf(self.config, self.scene)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)

        def oid(kind, name):
            i = mujoco.mj_name2id(self.model, kind, name)
            if i < 0:
                raise KeyError(name)
            return i

        J, A = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR
        self.joint_types = list(self.layout.joint_types)
        self.act_ids = np.array([[oid(A, a) for a in m.actuators] for m in self.layout.modules])
        jids = np.array([[oid(J, j) for j in m.joints] for m in self.layout.modules])
        self.jnt_qadr = self.model.jnt_qposadr[jids]
        self.jnt_dadr = self.model.jnt_dofadr[jids]
        self.ctrl_lo = self.model.actuator_ctrlrange[self.act_ids, 0]
        self.ctrl_hi = self.model.actuator_ctrlrange[self.act_ids, 1]
        self.head_id = oid(mujoco.mjtObj.mjOBJ_BODY, self.layout.head_body)
        self.module_body_ids = np.array([oid(mujoco.mjtObj.mjOBJ_BODY, m.body)
                                         for m in self.layout.modules])
        cam_cfg = self.config.module.camera
        self.tactile: Dict[int, TactileModule] = {
            m.index: TactileModule(self.model, m.skin, cam_cfg)
            for m in self.layout.modules if m.skin is not None}
        self._mocap = None
        if self.layout.indenter_body:
            bid = oid(mujoco.mjtObj.mjOBJ_BODY, self.layout.indenter_body)
            self._mocap = int(self.model.body_mocapid[bid])
        mujoco.mj_forward(self.model, self.data)

    # ---- basics ------------------------------------------------------------
    @property
    def n_modules(self) -> int:
        return len(self.layout.modules)

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def sensorised_modules(self):
        return sorted(self.tactile)

    def reset(self, settle: float = 0.3, park_indenter: bool = True):
        """Reset to the straight pose and let the skin settle on the floor."""
        self._mj.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = 0.0
        if park_indenter:
            self.park_indenter()
        self._mj.mj_forward(self.model, self.data)
        if settle > 0:
            self.step(int(round(settle / self.model.opt.timestep)))
            self.data.time = 0.0

    def step(self, nstep: int = 1):
        self._mj.mj_step(self.model, self.data, nstep=nstep)

    # ---- joints / servos -----------------------------------------------------
    def joint_positions(self) -> np.ndarray:
        """(n_modules, n_joint_types) servo joint angles."""
        return self.data.qpos[self.jnt_qadr].copy()

    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.jnt_dadr].copy()

    def servo_torques(self) -> np.ndarray:
        return self.data.actuator_force[self.act_ids].copy()

    def set_targets(self, targets: Targets):
        """Servo position targets: (n_modules, n_joint_types) array, or a
        dict {joint_type: (n_modules,)} like the gaits return."""
        if isinstance(targets, Mapping):
            q = np.zeros(self.act_ids.shape)
            for c, name in enumerate(self.joint_types):
                if name in targets:
                    q[:, c] = targets[name]
        else:
            q = np.asarray(targets, dtype=float).reshape(self.act_ids.shape)
        self.data.ctrl[self.act_ids] = np.clip(q, self.ctrl_lo, self.ctrl_hi)

    def run_gait(self, gait: Callable, duration: float, control_dt: float = 0.02,
                 callback: Optional[Callable] = None, t0: Optional[float] = None):
        """Run `gait(t, n)` for `duration` seconds. `callback(snake)` is
        called after every control step (return True to stop early)."""
        k = max(1, int(round(control_dt / self.model.opt.timestep)))
        start = self.time if t0 is None else t0
        end = self.time + duration
        while self.time < end:
            self.set_targets(gait(self.time - start, self.n_modules))
            self.step(k)
            if callback is not None and callback(self):
                break

    # ---- body state -------------------------------------------------------------
    def head_position(self) -> np.ndarray:
        return self.data.xpos[self.head_id].copy()

    def com(self) -> np.ndarray:
        return self.data.subtree_com[self.head_id].copy()

    def module_pose(self, i: int):
        b = self.module_body_ids[i]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def bulb_center(self, i: int) -> np.ndarray:
        p, R = self.module_pose(i)
        return p + R @ np.array([self.config.module.bulb_center_x, 0.0, 0.0])

    # ---- indenter -----------------------------------------------------------------
    def move_indenter(self, pos):
        if self._mocap is None:
            raise RuntimeError("scene was built with indenter=False")
        self.data.mocap_pos[self._mocap] = pos

    def park_indenter(self):
        if self._mocap is not None:
            self.data.mocap_pos[self._mocap] = [0.0, 0.0, 5.0]

    # ---- tactile shortcuts -------------------------------------------------------------
    def tactile_indentation(self) -> Dict[int, np.ndarray]:
        return {i: t.indentation(self.data) for i, t in self.tactile.items()}

    def tactile_images(self, **kw) -> Dict[int, np.ndarray]:
        return {i: t.marker_image(self.data, **kw) for i, t in self.tactile.items()}

    def contact_forces(self) -> Dict[int, np.ndarray]:
        return {i: t.contact_forces(self.model, self.data) for i, t in self.tactile.items()}

    def save_xml(self, path: str):
        with open(path, "w") as f:
            f.write(self.xml)
