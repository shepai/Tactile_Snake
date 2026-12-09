"""Stable-Baselines3 callbacks: a progress bar and periodic policy videos.

    from softsnake.training import ProgressCallback, VideoCallback
    model.learn(total, callback=[ProgressCallback(total),
                                 VideoCallback(make_eval_env, every=100_000,
                                               video_dir="runs/x/videos")])

``VideoCallback`` keeps one extra env in the main process, made by
``make_eval_env()`` with ``render_mode="rgb_array"``. Every ``every``
timesteps it runs the current policy deterministically, on a fixed seed, at
the training envs' current curriculum difficulty, and writes
``video_dir/step_<timesteps>.mp4`` plus a row in ``video_dir/videos.csv``.
It reuses the training VecNormalize statistics, if any.

``ProgressCallback`` draws a tqdm bar (``pip install tqdm``; it falls back
to a printed line every 30 s) showing steps/s, mean episode return, success
rate, route progress and difficulty. It also logs ``task/*`` scalars to
TensorBoard.

Needs ``stable-baselines3``. On a headless machine set ``MUJOCO_GL=egl``
(or ``osmesa``) before importing mujoco, so the videos can render.
"""
from __future__ import annotations

import csv
import os
import time
from collections import deque
from typing import Callable, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .video import record_episode, write_video


def _difficulty(venv) -> Optional[float]:
    try:
        d = venv.get_attr("difficulty")
        return float(np.mean(d))
    except Exception:
        return None


def _normaliser(venv):
    """Observation normaliser of a (possibly wrapped) VecNormalize, or identity."""
    v = venv
    while v is not None:
        if hasattr(v, "normalize_obs") and hasattr(v, "obs_rms"):
            return v.normalize_obs
        v = getattr(v, "venv", None)
    return lambda o: o


class ProgressCallback(BaseCallback):
    def __init__(self, total_timesteps: int, window: int = 50, refresh: float = 0.5,
                 verbose: int = 0):
        super().__init__(verbose)
        self.total = int(total_timesteps)
        self.window = window
        self.refresh = refresh
        self.returns = deque(maxlen=window)
        self.successes = deque(maxlen=window)
        self.progress = deque(maxlen=window)
        self.difficulty = None
        self.videos = 0
        self._bar = None

    def _on_training_start(self):
        self._t0 = self._t_post = self._t_print = self._t_diff = time.time()
        self._n0 = self._last = self.num_timesteps
        try:
            from tqdm.auto import tqdm
            self._bar = tqdm(total=self.total, initial=0, unit="step", unit_scale=True,
                             dynamic_ncols=True, smoothing=0.05, desc="training")
        except ImportError:
            self._bar = None
            print("(pip install tqdm for a progress bar; printing every 30 s instead)")
        self.difficulty = _difficulty(self.training_env)

    def _on_step(self) -> bool:
        infos, dones = self.locals.get("infos", []), self.locals.get("dones", [])
        for info, done in zip(infos, dones):
            if not done:
                continue
            ep = info.get("episode")
            if ep is not None:
                self.returns.append(float(ep["r"]))
            if "success" in info:
                self.successes.append(float(info["success"]))
            if "progress" in info:
                self.progress.append(float(info["progress"]))
        now = time.time()
        done_steps = self.num_timesteps - self._n0
        if self._bar is not None:
            self._bar.update(self.num_timesteps - self._last)
        self._last = self.num_timesteps
        if now - self._t_diff > 20:
            self.difficulty = _difficulty(self.training_env)
            self._t_diff = now
        if self._bar is not None and now - self._t_post > self.refresh:
            self._bar.set_postfix_str(self._summary(), refresh=False)
            self._t_post = now
        elif self._bar is None and now - self._t_print > 30:
            pct = 100.0 * done_steps / max(self.total, 1)
            rate = done_steps / max(now - self._t0, 1e-9)
            eta = (self.total - done_steps) / max(rate, 1e-9)
            print(f"[{pct:5.1f}%] {done_steps:,}/{self.total:,} steps  {rate:,.0f} step/s  "
                  f"eta {eta / 60:.0f} min  {self._summary()}", flush=True)
            self._t_print = now
        return True

    def _on_rollout_end(self):
        if self.returns:
            self.logger.record("task/ep_return", float(np.mean(self.returns)))
        if self.successes:
            self.logger.record("task/success_rate", float(np.mean(self.successes)))
        if self.progress:
            self.logger.record("task/progress_m", float(np.mean(self.progress)))
        if self.difficulty is not None:
            self.logger.record("task/difficulty", self.difficulty)

    def _summary(self) -> str:
        s = []
        if self.returns:
            s.append(f"return {np.mean(self.returns):.1f}")
        if self.successes:
            s.append(f"success {100 * np.mean(self.successes):.0f}%")
        if self.progress:
            s.append(f"progress {np.mean(self.progress):.2f} m")
        if self.difficulty is not None:
            s.append(f"difficulty {self.difficulty:.2f}")
        if self.videos:
            s.append(f"videos {self.videos}")
        return "  ".join(s) or "waiting for first episodes"

    def _on_training_end(self):
        if self._bar is not None:
            self._bar.set_postfix_str(self._summary())
            self._bar.close()


class VideoCallback(BaseCallback):
    def __init__(self, make_env: Callable, every: int, video_dir: str,
                 max_seconds: float = 20.0, fps: float = 25.0, deterministic: bool = True,
                 tactile: bool = True, at_start: bool = True, at_end: bool = True,
                 eval_seed: int = 0, ext: str = ".mp4",
                 progress: Optional[ProgressCallback] = None, verbose: int = 1):
        super().__init__(verbose)
        self.make_env = make_env
        self.every = int(every)
        self.video_dir = video_dir
        self.max_seconds, self.fps = max_seconds, fps
        self.deterministic = deterministic
        self.tactile = tactile
        self.at_start, self.at_end = at_start, at_end
        self.eval_seed = eval_seed
        self.ext = ext
        self.progress = progress
        self._env = None
        self._last = 0

    def _on_training_start(self):
        os.makedirs(self.video_dir, exist_ok=True)
        self._last = self.num_timesteps
        if self.at_start:
            self.record()

    def _on_step(self) -> bool:
        if self.every > 0 and self.num_timesteps - self._last >= self.every:
            self.record()
        return True

    def _on_training_end(self):
        if self.at_end and self.num_timesteps != self._last:
            self.record()
        if self._env is not None:
            self._env.close()
            self._env = None

    def record(self) -> Optional[str]:
        n = self.num_timesteps
        self._last = n
        try:
            if self._env is None:
                self._env = self.make_env()
            env = self._env
            d = _difficulty(self.training_env)
            if d is not None and hasattr(env, "set_difficulty"):
                env.set_difficulty(round(d, 2))
            norm = _normaliser(self.training_env)

            def policy(obs):
                a, _ = self.model.predict(norm(np.asarray(obs)), deterministic=self.deterministic)
                return a

            frames, st = record_episode(env, policy, max_seconds=self.max_seconds, fps=self.fps,
                                        label=f"step {n:,}", tactile=self.tactile,
                                        reset_kwargs={"seed": self.eval_seed})
            path = write_video(frames, os.path.join(self.video_dir, f"step_{n:010d}{self.ext}"),
                               self.fps)
        except Exception as e:     # never kill a training run over a video
            if self.verbose:
                print(f"\n[video] step {n:,}: failed ({type(e).__name__}: {e})", flush=True)
            return None
        self._log(n, path, st)
        return path

    def _log(self, n, path, st):
        index = os.path.join(self.video_dir, "videos.csv")
        new = not os.path.exists(index)
        with open(index, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timesteps", "file", "difficulty", "progress_m", "route_m",
                            "success", "ending", "return", "seconds"])
            w.writerow([n, os.path.basename(path), st["difficulty"], round(st["progress"], 3),
                        round(st["route_length"], 3), st["success"], st["ending"],
                        round(st["ret"], 2), round(st["seconds"], 2)])
        self.logger.record("video/progress_m", st["progress"])
        self.logger.record("video/success", float(st["success"]))
        if self.progress is not None:
            self.progress.videos += 1
        if self.verbose:
            msg = (f"[video] step {n:,}: {os.path.basename(path)}  {st['ending']}, "
                   f"{st['progress']:.2f}/{st['route_length']:.2f} m in {st['seconds']:.0f} s")
            bar = getattr(self.progress, "_bar", None)
            if bar is not None:
                bar.write(msg)
            else:
                print(msg, flush=True)
