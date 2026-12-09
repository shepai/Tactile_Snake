"""Scripted baseline on the terrain tasks: a serpenoid gait steered towards
the route (no learning). A starting point to compare RL against, and a quick
way to see whether a task is feasible at a difficulty. Untuned.

    python examples/task_baseline.py --terrain stairs --difficulty 0.2
    python examples/task_baseline.py --terrain pipe --gait lateral --frames out
"""
import argparse
import math
import os

import numpy as np

from softsnake import SnakeConfig, preset
from softsnake.tasks import SoftSnakeTaskEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", default="open")
    ap.add_argument("--difficulty", type=float, default=0.2)
    ap.add_argument("--gait", default="lateral")
    ap.add_argument("--modules", type=int, default=6)
    ap.add_argument("--sensorised", default="", help="e.g. 0,2 (default: none, for speed)")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--steer", type=float, default=0.6, help="pan offset per rad of heading error")
    ap.add_argument("--frames", default=None, help="folder for a PNG every 2 s")
    a = ap.parse_args()

    sens = [int(i) for i in a.sensorised.split(",") if i != ""]
    env = SoftSnakeTaskEnv(a.terrain, difficulty=a.difficulty,
                           config=SnakeConfig(n_modules=a.modules, sensorised=sens),
                           max_steps=int(a.seconds / 0.02), stall_time=None,
                           render_mode="rgb_array" if a.frames else None)
    obs, info = env.reset(seed=0)
    gait = preset(a.gait)
    kin = env.sim.kin
    n = env.sim.n_modules
    t, ret = 0.0, 0.0
    if a.frames:
        os.makedirs(a.frames, exist_ok=True)
        from softsnake.utils import save_png
    while True:
        cx, cy, _ = env._extra_obs("command")
        err = math.atan2(cy, cx)
        g = gait(t, n)
        pan = g["pan"] + np.clip(a.steer * err, -0.15, 0.15)
        act = np.stack([pan / kin.theta_hi, g["tilt"] / kin.theta_hi,
                        2 * g["comp"] / kin.c_max - 1], axis=1).ravel()
        obs, r, term, trunc, info = env.step(act)
        ret += r
        t += env.dt
        if a.frames and int(t / env.dt) % int(2.0 / env.dt) == 0:
            save_png(os.path.join(a.frames, f"frame_{t:06.1f}.png"), env.render())
        if int(t / env.dt) % int(5.0 / env.dt) == 0:
            print(f"t {t:6.1f} s  progress {info['progress']:5.2f} / {info['route_length']:.2f} m  "
                  f"segment {info['segment']:10s}  peak tension {info['tension'].max():5.1f} N")
        if term or trunc:
            break
    print(f"done: success {info['success']}, off route {info['off_route']}, "
          f"progress {info['progress']:.2f} m, return {ret:.1f}")


if __name__ == "__main__":
    main()
