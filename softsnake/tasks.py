"""Terrain tasks for RL: get through pipes, over pipes, up stairs, over rough
ground and slippery patches, or the whole obstacle course.

    import gymnasium as gym, softsnake.tasks
    env = gym.make("SoftSnakeStairs-v1", difficulty=0.3)

Registered tasks (all take the SoftSnakeTaskEnv keyword arguments):

    SoftSnakeOpen-v1        flat ground, reach the goal 2.6 m ahead
    SoftSnakeSurfaces-v1    ice / smooth / carpet / rubber patches
    SoftSnakeRough-v1       heightfield bumps (1 to 6 cm)
    SoftSnakeSlope-v1       ramp up (5 to 20 deg), plateau, ramp down
    SoftSnakeStairs-v1      2 to 5 steps up (3 to 12 cm), landing, down again
    SoftSnakePipeField-v1   pipes across the route to climb over, posts to weave between
    SoftSnakePipe-v1        crawl through a pipe (ID 170 to 120 mm, elbows up to 90 deg)
    SoftSnakeCourse-v1      all of the above in a row (about 20 m)

Each episode the snake spawns straight behind the start line facing +x, with
a little random yaw and sideways offset. The goal is the end of the route.

Reward per step:
    progress  * (metres gained along the route by the centre of mass) / dt
  - ctrl_cost * |action|^2
  - overload_cost * (tendon tension above the motors' rated pull, summed) [N]
  - lateral_cost * (head's distance from the route) [m]
  + success_bonus on reaching the goal, - fail_penalty on leaving the route

Episodes end on success, when the head leaves the route (off the side of the
stairs, or outside the pipe while in the pipe section), or on NaNs. They are
truncated at max_steps, or if progress stalls for stall_time seconds.

Observations add to the SoftSnakeEnv parts (default: encoders, tension,
head IMU, tactile):
    "command"        heading to a point ``lookahead`` m along the route, in the
                     head frame (cos, sin), and the fraction of the route left.
                     An operator's joystick could provide the same on the robot.
    "route_ahead"    privileged: height of the route 0.2..1.0 m ahead relative
                     to the head, and the head's lateral offset from the route.

Terrain randomisation: a new terrain (new seed) every ``rebuild_every``
episodes (recompiling the model takes a second or two), plus per-episode
friction and motor-speed noise. With ``curriculum=True`` the difficulty
moves up or down by ``curriculum_step`` with the success rate over the last
``curriculum_window`` episodes.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from typing import Optional, Sequence

import numpy as np
import gymnasium as gym

from .config import SceneConfig, SnakeConfig
from .env import DEFAULT_OBS, SoftSnakeEnv
from .sim import SoftSnake
from .terrain import TERRAINS

DEFAULT_TASK_OBS = DEFAULT_OBS + ("command",)


class SoftSnakeTaskEnv(SoftSnakeEnv):
    def __init__(self, terrain: str = "course", difficulty: float = 0.3,
                 config: Optional[SnakeConfig] = None, scene: Optional[SceneConfig] = None,
                 seed: int = 0, rebuild_every: int = 10, curriculum: bool = False,
                 curriculum_window: int = 20, curriculum_up: float = 0.7,
                 curriculum_down: float = 0.2, curriculum_step: float = 0.1,
                 spawn_yaw_noise: float = 0.15, spawn_y_noise: float = 0.05,
                 friction_noise: float = 0.2, motor_speed_noise: float = 0.1,
                 progress_weight: float = 1.0, success_bonus: float = 10.0,
                 fail_penalty: float = 5.0, lateral_cost: float = 0.0,
                 stall_time: Optional[float] = 20.0, stall_distance: float = 0.05,
                 lookahead: float = 0.5, max_steps: Optional[int] = None,
                 min_speed: float = 0.03, obs_parts: Sequence[str] = DEFAULT_TASK_OBS,
                 **kwargs):
        scene = replace(scene or SceneConfig(), terrain=terrain,
                        difficulty=float(np.clip(difficulty, 0, 1)), seed=seed,
                        indenter=False)
        self.difficulty = scene.difficulty
        self._terrain_seed = seed
        self.rebuild_every = rebuild_every
        self.curriculum = curriculum
        self.curriculum_up, self.curriculum_down = curriculum_up, curriculum_down
        self.curriculum_step = curriculum_step
        self._results = deque(maxlen=curriculum_window)
        self.spawn_yaw_noise, self.spawn_y_noise = spawn_yaw_noise, spawn_y_noise
        self.friction_noise, self.motor_speed_noise = friction_noise, motor_speed_noise
        self.progress_weight, self.success_bonus = progress_weight, success_bonus
        self.fail_penalty, self.lateral_cost = fail_penalty, lateral_cost
        self.stall_time, self.stall_distance = stall_time, stall_distance
        self.lookahead = lookahead
        self.min_speed = min_speed
        self._auto_steps = max_steps is None
        self._episodes = 0
        self._dirty = False
        super().__init__(config=config, scene=scene, max_steps=max_steps or 1000,
                         obs_parts=obs_parts, **kwargs)
        self._after_build()

    # ---- terrain (re)building ----------------------------------------------
    @property
    def terrain(self):
        return self.sim.layout.terrain

    def _after_build(self):
        m = self.sim.model
        self._base_friction = m.geom_friction.copy()
        self._base_rpm = self.sim.config.module.actuation.motor_rpm
        import mujoco
        self._root_qadr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root")])
        if self._auto_steps:   # enough time to finish at min_speed
            remaining = self.terrain.length - self.terrain.start_s
            self.max_steps = int(math.ceil(remaining / self.min_speed / self.dt))
        if self.sim.n_modules * self.sim.config.module.pitch + 0.3 > self.terrain.start_s:
            raise ValueError("terrain route starts too close behind the snake")

    def _rebuild(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        scene = replace(self.sim.scene, difficulty=self.difficulty, seed=self._terrain_seed)
        self.sim = SoftSnake(self.sim.config, scene)
        self.sim.config.module.actuation.motor_rpm = self._base_rpm
        self._after_build()
        self._dirty = False

    def set_difficulty(self, difficulty: float):
        """Takes effect at the next reset (rebuilds the terrain)."""
        d = float(np.clip(difficulty, 0.0, 1.0))
        if d != self.difficulty:
            self.difficulty = d
            self._dirty = True

    # ---- gym API --------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        options = options or {}
        if "difficulty" in options:
            self.set_difficulty(options["difficulty"])
        if self.rebuild_every and self._episodes > 0 and self._episodes % self.rebuild_every == 0:
            self._terrain_seed = int(self.np_random.integers(1 << 30))
            self._dirty = True
        if "terrain_seed" in options:
            self._terrain_seed = int(options["terrain_seed"])
            self._dirty = True
        if self._dirty:
            self._rebuild()
        self._episodes += 1

        sim, rng = self.sim, self.np_random
        m, d = sim.model, sim.data
        # domain randomisation
        f = 1.0 + rng.uniform(-self.friction_noise, self.friction_noise)
        m.geom_friction[:, 0] = self._base_friction[:, 0] * f
        sim.config.module.actuation.motor_rpm = self._base_rpm * (
            1.0 + rng.uniform(-self.motor_speed_noise, self.motor_speed_noise))
        # spawn: straight, behind the start line, small yaw / sideways offset
        sim.reset(settle=0.0)
        yaw = rng.uniform(-self.spawn_yaw_noise, self.spawn_yaw_noise)
        q = d.qpos[self._root_qadr:self._root_qadr + 7]
        q[1] += rng.uniform(-self.spawn_y_noise, self.spawn_y_noise)
        q[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        import mujoco
        mujoco.mj_forward(m, d)
        if self.init_noise > 0:
            self._apply_action(rng.uniform(-self.init_noise, self.init_noise,
                                           self.action_space.shape))
        sim.step(int(round(0.3 / m.opt.timestep)))
        d.time = 0.0
        self._steps = 0
        self._s, _ = self.terrain.progress(sim.com())
        self._best_s, self._best_t = self._s, 0.0
        return self._obs(), self._info(0.0, False, False)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1, 1)
        self._apply_action(a)
        self.sim.step(self.frame_skip)
        T, sim = self.terrain, self.sim
        s, _ = T.progress(sim.com())
        s_head, lat_head = T.progress(sim.head_position())
        gained = s - self._s
        self._s = s
        ten = sim.tendon_tensions()
        over = float(np.sum(np.clip(ten - sim.act_cfg.rated_pull, 0.0, None)))
        reward = (self.progress_weight * gained / self.dt
                  - self.ctrl_cost * float(np.sum(a ** 2))
                  - self.overload_cost * over - self.lateral_cost * lat_head)
        success = s >= T.length - T.goal_radius
        off_route = lat_head > T.lateral_limit(s_head)
        obs = self._obs()
        bad = not np.all(np.isfinite(obs))
        if success:
            reward += self.success_bonus
        if off_route or bad:
            reward -= self.fail_penalty
        self._steps += 1
        t = self._steps * self.dt
        if s > self._best_s + self.stall_distance:
            self._best_s, self._best_t = s, t
        stalled = self.stall_time is not None and t - self._best_t > self.stall_time
        terminated = bool(success or off_route or bad)
        truncated = bool(not terminated and (self._steps >= self.max_steps or stalled))
        if terminated or truncated:
            self._end_episode(success)
        info = self._info(gained / self.dt, success, off_route)
        info.update(tension=ten, overload=over, stalled=stalled, lateral=lat_head)
        return obs, float(reward), terminated, truncated, info

    def _end_episode(self, success: bool):
        self._results.append(bool(success))
        if self.curriculum and len(self._results) == self._results.maxlen:
            rate = float(np.mean(self._results))
            if rate >= self.curriculum_up:
                self.set_difficulty(self.difficulty + self.curriculum_step)
                self._results.clear()
            elif rate <= self.curriculum_down:
                self.set_difficulty(self.difficulty - self.curriculum_step)
                self._results.clear()

    def _info(self, speed, success, off_route):
        T = self.terrain
        s = self._s
        return {"progress": s - T.start_s, "route_length": T.length - T.start_s,
                "fraction": float(np.clip((s - T.start_s) / (T.length - T.start_s), 0, 1)),
                "segment": T.segment_at(s), "speed": speed, "success": bool(success),
                "off_route": bool(off_route), "difficulty": self.difficulty,
                "com": self.sim.com()}

    # ---- observations ------------------------------------------------------------
    def _extra_obs(self, part):
        T, sim = self.terrain, self.sim
        if part == "command":
            p = sim.head_position()
            s_h, _ = T.progress(p)
            tgt = T.point_at(s_h + self.lookahead)
            R = sim.data.xmat[sim.head_id].reshape(3, 3)
            v = R.T @ (tgt - p)
            n = math.hypot(v[0], v[1]) + 1e-9
            left = (T.length - max(self._s if hasattr(self, "_s") else 0.0, T.start_s)) / \
                (T.length - T.start_s)
            return [v[0] / n, v[1] / n, left]
        if part == "route_ahead":
            p = sim.head_position()
            s_h, lat = T.progress(p)
            dz = [T.point_at(s_h + k)[2] - p[2] for k in (0.2, 0.4, 0.6, 0.8, 1.0)]
            return dz + [lat]
        return super()._extra_obs(part)


def _register():
    names = {"open": "Open", "surfaces": "Surfaces", "rough": "Rough", "slope": "Slope",
             "stairs": "Stairs", "pipe_field": "PipeField", "pipe": "Pipe",
             "course": "Course"}
    assert set(names) == set(TERRAINS)
    for t, n in names.items():
        gym.register(id=f"SoftSnake{n}-v1", entry_point="softsnake.tasks:SoftSnakeTaskEnv",
                     kwargs={"terrain": t})


_register()
