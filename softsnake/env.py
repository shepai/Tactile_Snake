"""Gymnasium environment (optional: needs `pip install gymnasium`).

Action: normalised servo targets in [-1, 1], one per module joint.
Observation (flat float32):
    servo angles, servo velocities           2 * n_modules * n_joint_types
    head quaternion, head velocity, gyro     4 + 3 + 3
    tactile                                  per sensorised module:
        "indentation": n_nodes   |  "displacement": 3 * n_nodes  |  "none"
Reward: COM velocity along `direction` minus a control cost.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import SceneConfig, SnakeConfig
from .sim import SoftSnake


class SoftSnakeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, config: Optional[SnakeConfig] = None,
                 scene: Optional[SceneConfig] = None, frame_skip: int = 10,
                 max_steps: int = 1000, direction: Sequence[float] = (1.0, 0.0),
                 tactile_obs: str = "indentation", ctrl_cost: float = 1e-3,
                 tactile_scale: float = 100.0, init_noise: float = 0.05,
                 render_mode: Optional[str] = None,
                 render_size: Sequence[int] = (480, 640)):
        self.sim = SoftSnake(config, scene)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        d = np.asarray(direction, dtype=float)
        self.direction = d / np.linalg.norm(d)
        self.tactile_obs = tactile_obs
        self.ctrl_cost = ctrl_cost
        self.tactile_scale = tactile_scale   # metres -> ~unit range
        self.init_noise = init_noise
        self.render_mode = render_mode
        self.render_size = tuple(render_size)
        self._renderer = None
        self._steps = 0

        n_act = self.sim.act_ids.size
        self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (len(self._obs()),),
                                            np.float32)

    @property
    def dt(self) -> float:
        return self.sim.model.opt.timestep * self.frame_skip

    def _tactile(self):
        if self.tactile_obs == "none":
            return []
        out = []
        for t in self.sim.tactile.values():
            if self.tactile_obs == "indentation":
                out.append(t.indentation(self.sim.data))
            elif self.tactile_obs == "displacement":
                out.append(t.displacement(self.sim.data).ravel())
            else:
                raise ValueError(self.tactile_obs)
        return [self.tactile_scale * np.concatenate(out)] if out else []

    def _obs(self) -> np.ndarray:
        s, d = self.sim, self.sim.data
        parts = [s.joint_positions().ravel(), s.joint_velocities().ravel(),
                 d.sensor("head_quat").data, d.sensor("head_vel").data,
                 d.sensor("head_gyro").data] + self._tactile()
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(settle=0.0)
        if self.init_noise > 0:
            q = self.np_random.uniform(-self.init_noise, self.init_noise,
                                       self.sim.jnt_qadr.shape)
            self.sim.data.qpos[self.sim.jnt_qadr] = q
            self.sim.set_targets(q)

        self.sim.step(int(round(0.2 / self.sim.model.opt.timestep)))
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1, 1).reshape(self.sim.act_ids.shape)
        mid = 0.5 * (self.sim.ctrl_hi + self.sim.ctrl_lo)
        half = 0.5 * (self.sim.ctrl_hi - self.sim.ctrl_lo)
        self.sim.set_targets(mid + a * half)
        p0 = self.sim.com()[:2]
        self.sim.step(self.frame_skip)
        p1 = self.sim.com()[:2]
        vel = float(np.dot((p1 - p0) / self.dt, self.direction))
        reward = vel - self.ctrl_cost * float(np.sum(a ** 2))
        self._steps += 1
        truncated = self._steps >= self.max_steps
        obs = self._obs()
        terminated = not np.all(np.isfinite(obs))
        info = {"velocity": vel, "com": p1}
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        import mujoco
        if self._renderer is None:
            h, w = self.render_size
            self._renderer = mujoco.Renderer(self.sim.model, h, w)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._cam.trackbodyid = self.sim.head_id
            self._cam.distance, self._cam.elevation, self._cam.azimuth = 1.6, -35, 120
        self._renderer.update_scene(self.sim.data, camera=self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register(id="SoftSnake-v0", entry_point="softsnake.env:SoftSnakeEnv")
