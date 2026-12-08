"""High-level simulator wrapper.

The control interface matches the hardware: each module has four motors
whose encoders read spool angle. You can command them directly
(``set_spool_targets``), or give a bend (``set_targets``: pan, tilt, comp
per module), which goes through the same constant-curvature map the real
controller uses. The motors then slew at N20 speed (slower under load),
and the tendons can only pull.
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Mapping, Optional, Union

import numpy as np

from .builder import build_mjcf
from .config import SceneConfig, SnakeConfig
from .geometry import ModuleGeometry
from .kinematics import TendonKinematics, slew_spools
from .tactile import TactileModule

Targets = Union[np.ndarray, Mapping[str, np.ndarray]]
BEND_KEYS = ("pan", "tilt", "comp")


class SoftSnake:
    """Build, compile and drive the modular tendon-driven tactile snake.

    >>> snake = SoftSnake(SnakeConfig(n_modules=6), SceneConfig(terrain="pegs"))
    >>> snake.reset()
    >>> snake.run_gait(preset("lateral"), duration=5.0)
    >>> snake.tactile[2].marker_image(snake.data, camera="ring")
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
        self.geometry = ModuleGeometry(self.config.module)
        self.kin = TendonKinematics(self.config.module)
        self.act_cfg = self.config.module.actuation

        def oid(kind, name):
            i = mujoco.mj_name2id(self.model, kind, name)
            if i < 0:
                raise KeyError(name)
            return i

        O = mujoco.mjtObj
        mods = self.layout.modules
        self.act_ids = np.array([[oid(O.mjOBJ_ACTUATOR, a) for a in m.actuators] for m in mods])
        self.tendon_ids = np.array([[oid(O.mjOBJ_TENDON, t) for t in m.tendons] for m in mods])
        jids = np.array([[[oid(O.mjOBJ_JOINT, j) for j in gap] for gap in m.joints]
                         for m in mods])                     # (n, gaps, 3)
        self.jnt_qadr = self.model.jnt_qposadr[jids]
        self.jnt_dadr = self.model.jnt_dofadr[jids]
        self.head_id = oid(O.mjOBJ_BODY, self.layout.head_body)
        self.station_ids = np.array([[oid(O.mjOBJ_BODY, s) for s in m.stations] for m in mods])
        self.module_body_ids = self.station_ids[:, 0]
        cam_cfg = self.config.module.camera
        self.tactile: Dict[int, TactileModule] = {
            m.index: TactileModule(self.model, m.skin, cam_cfg)
            for m in mods if m.skin is not None}
        self._mocap = None
        if self.layout.indenter_body:
            bid = oid(O.mjOBJ_BODY, self.layout.indenter_body)
            self._mocap = int(self.model.body_mocapid[bid])
        self._spool = np.zeros(self.act_ids.shape)
        self._spool_tgt = np.zeros(self.act_ids.shape)
        self._warned_roll = False
        self._apply_ctrl()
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
        """Reset to the straight, pre-tensioned pose and let it settle."""
        self._mj.mj_resetData(self.model, self.data)
        self._spool[:] = 0.0
        self._spool_tgt[:] = 0.0
        self._apply_ctrl()
        if park_indenter:
            self.park_indenter()
        self._mj.mj_forward(self.model, self.data)
        if settle > 0:
            self.step(int(round(settle / self.model.opt.timestep)))
            self.data.time = 0.0

    def _apply_ctrl(self):
        self.data.ctrl[self.act_ids] = self.kin.ctrl_from_spool(self._spool)

    def step(self, nstep: int = 1):
        """Advance the physics. Motors slew towards their targets each step."""
        if not self.act_cfg.speed_limit:
            self._spool[:] = self._spool_tgt
            self._apply_ctrl()
            self._mj.mj_step(self.model, self.data, nstep=nstep)
            return
        dt = self.model.opt.timestep
        for _ in range(nstep):
            if not np.array_equal(self._spool, self._spool_tgt):
                self._spool = slew_spools(self._spool, self._spool_tgt,
                                          self.tendon_tensions(), dt, self.act_cfg)
                self._apply_ctrl()
            self._mj.mj_step(self.model, self.data)

    # ---- motors (hardware interface) ------------------------------------------
    def set_spool_targets(self, angles):
        """Motor targets, (n_modules, 4) spool angles [rad]; + reels in."""
        a = np.asarray(angles, dtype=float).reshape(self.act_ids.shape)
        self._spool_tgt = self.kin.clip_spool(a)

    def spool_angles(self) -> np.ndarray:
        """Motor encoder readings, (n_modules, 4) [rad]."""
        return self._spool.copy()

    def spool_targets(self) -> np.ndarray:
        return self._spool_tgt.copy()

    def tendon_lengths(self) -> np.ndarray:
        return self.data.ten_length[self.tendon_ids].copy()

    def tendon_tensions(self) -> np.ndarray:
        """Cable tension, (n_modules, 4) [N] (motor current on the robot)."""
        return np.clip(-self.data.actuator_force[self.act_ids], 0.0, None)

    def motor_torques(self) -> np.ndarray:
        return self.tendon_tensions() * self.act_cfg.spool_radius

    # ---- bend commands ------------------------------------------------------------
    def set_targets(self, targets: Targets, clamp: bool = True):
        """Bend targets: (n_modules, 3) array of [pan, tilt, comp], or a dict
        {"pan": (n,), "tilt": (n,), "comp": (n,)} like the gaits return.
        pan/tilt are whole-module bends [rad]; comp is shortening [m]."""
        n = self.n_modules
        if isinstance(targets, Mapping):
            if not self._warned_roll and np.any(np.asarray(targets.get("roll", 0.0)) != 0):
                warnings.warn("the v0.5 module has no roll joint; 'roll' is ignored")
                self._warned_roll = True
            q = np.zeros((n, 3))
            for c, k in enumerate(BEND_KEYS):
                if k in targets:
                    q[:, c] = targets[k]
        else:
            q = np.asarray(targets, dtype=float).reshape(n, 3)
        pan, tilt, comp = q[:, 0], q[:, 1], q[:, 2]
        if clamp:
            pan, tilt, comp = self.kin.clamp_bend(pan, tilt, comp)
        self.set_spool_targets(self.kin.spool_from_bend(pan, tilt, comp))

    def bend_commanded(self) -> np.ndarray:
        """(pan, tilt, comp) per module implied by the motor encoders."""
        return self.kin.bend_from_spool(self._spool)

    def bend_state(self) -> np.ndarray:
        """True (pan, tilt, comp) per module from the sim joints (privileged:
        the robot can't measure this directly)."""
        q = self.data.qpos[self.jnt_qadr]               # (n, gaps, 3)
        return np.stack([q[..., 0].sum(1), q[..., 1].sum(1), q[..., 2].sum(1)], axis=1)

    def bend_velocity(self) -> np.ndarray:
        v = self.data.qvel[self.jnt_dadr]
        return np.stack([v[..., 0].sum(1), v[..., 1].sum(1), v[..., 2].sum(1)], axis=1)

    # backwards-compatible names
    joint_positions = bend_state
    joint_velocities = bend_velocity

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
        """Pose of module i's front station (its frame is the front mating face)."""
        b = self.module_body_ids[i]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def station_pose(self, i: int, s: int):
        b = self.station_ids[i, s]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def body_point(self, i: int, bz: float, az_deg: float = 90.0,
                   radius: float = 0.0) -> np.ndarray:
        """World position of a point on module i's body: `bz` along the body
        from the rear ring [m], at azimuth `az_deg` and `radius`. Rides on
        the station under that point."""
        g = self.geometry
        s = int(g.station_of_bz(bz)[0])
        p, R = self.station_pose(i, s)
        a = np.radians(az_deg)
        local = np.array([float(g.Xb(bz)) - self.layout.modules[i].station_frame_x[s],
                          radius * np.cos(a), radius * np.sin(a)])
        return p + R @ local

    def body_center(self, i: int) -> np.ndarray:
        return self.body_point(i, 0.5 * self.geometry.L)

    bulb_center = body_center   # old name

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

    def tactile_images(self, camera: str = "ring", **kw) -> Dict[int, np.ndarray]:
        return {i: t.marker_image(self.data, camera=camera, **kw)
                for i, t in self.tactile.items()}

    def contact_forces(self) -> Dict[int, np.ndarray]:
        return {i: t.contact_forces(self.model, self.data) for i, t in self.tactile.items()}

    def save_xml(self, path: str):
        with open(path, "w") as f:
            f.write(self.xml)
