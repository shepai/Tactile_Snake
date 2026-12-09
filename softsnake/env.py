"""Gymnasium environment (optional: needs `pip install gymnasium`).

Registered as ``SoftSnake-v1`` (v0 was the old pan/tilt/roll servo snake).
Terrain tasks with goals (pipes, stairs, rough ground...) are in tasks.py.

Actions (``action_mode``), all in [-1, 1]:
    "bend"   per module [pan, tilt, comp]: pan/tilt scale to +-30 deg and are
             clamped to a cone (24 deg at full length, 30 deg once 5 mm
             shorter); comp maps [-1, 1] -> [0, max_compression].
             Goes through the same constant-curvature map as the robot.
    "spool"  per module 4 motor targets: 0 = rest, +1 = fully reeled in,
             -1 = fully paid out. This is the raw hardware command.
Motors slew at N20 speed, so a policy can't jump the body around.

Observation (flat float32), parts chosen with ``obs_parts``. The default
uses only signals the real robot has:
    "encoders"   spool angles / max                   4 * n_modules
    "tension"    tendon tension / rated pull           4 * n_modules
                 (motor current on the robot)
    "head_imu"   head orientation quaternion + gyro    4 + 3
                 (needs an IMU in the head)
    "tactile"    per sensorised module, ``tactile_obs``:
        "indentation": 360 | "displacement": 3 * 360 |
        "markers": 2 cameras * 360 * 2 normalised pixel coords | "none"
Privileged (sim only, for critics / teachers):
    "bend"       true (pan, tilt, comp) per module      3 * n_modules
    "head_vel"   head linear velocity                   3
Reward: COM velocity along `direction`, minus a control cost and a cost
for pulling harder than the motors' rated torque.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import SceneConfig, SnakeConfig
from .sim import SoftSnake

DEFAULT_OBS = ("encoders", "tension", "head_imu", "tactile")


class SoftSnakeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, config: Optional[SnakeConfig] = None,
                 scene: Optional[SceneConfig] = None, frame_skip: int = 20,
                 max_steps: int = 1000, direction: Sequence[float] = (1.0, 0.0),
                 action_mode: str = "bend", obs_parts: Sequence[str] = DEFAULT_OBS,
                 tactile_obs: str = "indentation", ctrl_cost: float = 1e-3,
                 overload_cost: float = 1e-3, tactile_scale: float = 250.0,
                 init_noise: float = 0.05, render_mode: Optional[str] = None,
                 render_size: Sequence[int] = (480, 640),
                 render_camera: Optional[dict] = None):
        if action_mode not in ("bend", "spool"):
            raise ValueError(f"action_mode must be 'bend' or 'spool', not {action_mode!r}")
        self.sim = SoftSnake(config, scene)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        d = np.asarray(direction, dtype=float)
        self.direction = d / np.linalg.norm(d)
        self.action_mode = action_mode
        self.obs_parts = tuple(obs_parts)
        self.tactile_obs = tactile_obs
        self.ctrl_cost = ctrl_cost
        self.overload_cost = overload_cost
        self.tactile_scale = tactile_scale   # metres -> ~unit range (4 mm -> 1)
        self.init_noise = init_noise
        self.render_mode = render_mode
        self.render_size = tuple(render_size)
        # tracking camera: distance [m], elevation / azimuth [deg], and what it
        # follows: "middle" (the middle module) or "head"
        self.render_camera = dict(distance=2.0, elevation=-35.0, azimuth=120.0, track="middle")
        self.render_camera.update(render_camera or {})
        self._renderer = None
        self._steps = 0

        n = self.sim.n_modules
        n_act = n * (3 if action_mode == "bend" else 4)
        self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (len(self._obs()),),
                                            np.float32)

    @property
    def dt(self) -> float:
        return self.sim.model.opt.timestep * self.frame_skip

    # ---- actions ---------------------------------------------------------
    def _apply_action(self, a: np.ndarray):
        kin = self.sim.kin
        n = self.sim.n_modules
        if self.action_mode == "bend":
            a = a.reshape(n, 3)
            pan = a[:, 0] * kin.theta_hi
            tilt = a[:, 1] * kin.theta_hi
            comp = 0.5 * (a[:, 2] + 1.0) * kin.c_max
            self.sim.set_targets(np.stack([pan, tilt, comp], axis=1))
        else:
            a = a.reshape(n, 4)
            self.sim.set_spool_targets(np.where(a >= 0, a * kin.spool_max_in,
                                                a * kin.spool_max_out))

    # ---- observations -------------------------------------------------------
    def _tactile(self):
        if self.tactile_obs == "none":
            return []
        out = []
        d = self.sim.data
        c = self.sim.config.module.camera
        for t in self.sim.tactile.values():
            if self.tactile_obs == "indentation":
                out.append(self.tactile_scale * t.indentation(d))
            elif self.tactile_obs == "displacement":
                out.append(self.tactile_scale * t.displacement(d).ravel())
            elif self.tactile_obs == "markers":
                for cam in t.cameras:
                    uv, vis = t.marker_pixels(d, camera=cam)
                    uv = np.where(vis[:, None], uv / [c.width, c.height] * 2 - 1, -2.0)
                    out.append(uv.ravel())
            else:
                raise ValueError(self.tactile_obs)
        return [np.concatenate(out)] if out else []

    def _obs(self) -> np.ndarray:
        s, d, kin = self.sim, self.sim.data, self.sim.kin
        parts = []
        for p in self.obs_parts:
            if p == "encoders":
                parts.append((s.spool_angles() / kin.spool_max_in).ravel())
            elif p == "tension":
                parts.append((s.tendon_tensions() / s.act_cfg.rated_pull).ravel())
            elif p == "head_imu":
                parts += [d.sensor("head_quat").data, d.sensor("head_gyro").data]
            elif p == "tactile":
                parts += self._tactile()
            elif p == "bend":
                b = s.bend_state()
                parts.append((b / [kin.theta_hi, kin.theta_hi, kin.c_max]).ravel())
            elif p == "head_vel":
                parts.append(d.sensor("head_vel").data)
            else:
                parts.append(np.asarray(self._extra_obs(p), dtype=float).ravel())
        return np.concatenate(parts).astype(np.float32)

    def _extra_obs(self, part: str) -> np.ndarray:
        """Hook for subclasses to add observation parts."""
        raise ValueError(f"unknown obs part {part!r}")

    # ---- gym API ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(settle=0.0)
        if self.init_noise > 0:
            a = self.np_random.uniform(-self.init_noise, self.init_noise,
                                       self.action_space.shape)
            self._apply_action(a)
        self.sim.step(int(round(0.3 / self.sim.model.opt.timestep)))
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1, 1)
        self._apply_action(a)
        p0 = self.sim.com()[:2]
        self.sim.step(self.frame_skip)
        p1 = self.sim.com()[:2]
        vel = float(np.dot((p1 - p0) / self.dt, self.direction))
        ten = self.sim.tendon_tensions()
        over = float(np.sum(np.clip(ten - self.sim.act_cfg.rated_pull, 0.0, None)))
        reward = vel - self.ctrl_cost * float(np.sum(a ** 2)) - self.overload_cost * over
        self._steps += 1
        truncated = self._steps >= self.max_steps
        obs = self._obs()
        terminated = not np.all(np.isfinite(obs))
        info = {"velocity": vel, "com": p1, "tension": ten, "overload": over}
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        import mujoco
        if self._renderer is None:
            h, w = self.render_size
            g = self.sim.model.vis.global_           # grow the offscreen buffer if needed
            g.offwidth, g.offheight = max(g.offwidth, w), max(g.offheight, h)
            self._renderer = mujoco.Renderer(self.sim.model, h, w)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            track = self.render_camera.get("track", "middle")
            self._cam.trackbodyid = (self.sim.head_id if track == "head" else
                                     int(self.sim.module_body_ids[self.sim.n_modules // 2]))
            c = self.render_camera
            self._cam.distance, self._cam.elevation = c["distance"], c["elevation"]
            self._cam.azimuth = c["azimuth"]
        self._renderer.update_scene(self.sim.data, camera=self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register(id="SoftSnake-v1", entry_point="softsnake.env:SoftSnakeEnv")
