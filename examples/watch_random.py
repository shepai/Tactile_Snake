"""Watch the snake live in the MuJoCo viewer under random actions.

    python examples/watch_random.py                     # smooth random actions
    python examples/watch_random.py --mode raw          # new random action every step
    python examples/watch_random.py --terrain pegs --modules 8 --tactile 2

On macOS run it with `mjpython` instead of `python` (the passive viewer
needs it). Close the viewer window to stop.

--mode smooth : a new random target every --hold seconds, low-pass filtered
                so the motors glide between them (much nicer to watch)
--mode raw    : env.action_space.sample() every control step, i.e. exactly
                what an untrained RL policy would send (very twitchy)
--tactile N   : also show module N's two internal cameras (needs opencv-python)
--action-mode : "bend" (pan, tilt, comp per module) or "spool" (raw motor targets)
"""
import argparse
import time

import numpy as np
import mujoco
import mujoco.viewer

from softsnake import SceneConfig, SnakeConfig
from softsnake.env import SoftSnakeEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", type=int, default=6)
    ap.add_argument("--terrain", default="flat", choices=["flat", "pegs", "rubble", "texture"])
    ap.add_argument("--mode", default="smooth", choices=["smooth", "raw"])
    ap.add_argument("--hold", type=float, default=0.8, help="seconds per random target (smooth)")
    ap.add_argument("--smoothing", type=float, default=0.15, help="0-1, lower = smoother")
    ap.add_argument("--scale", type=float, default=0.7, help="shrink actions (1 = full joint range)")
    ap.add_argument("--frame-skip", type=int, default=20)
    ap.add_argument("--action-mode", default="bend", choices=["bend", "spool"])
    ap.add_argument("--episode", type=float, default=30.0, help="seconds before auto reset")
    ap.add_argument("--tactile", type=int, default=None, help="module index to show")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    env = SoftSnakeEnv(SnakeConfig(n_modules=a.modules), SceneConfig(terrain=a.terrain),
                       frame_skip=a.frame_skip, max_steps=10**9, action_mode=a.action_mode)
    sim = env.sim
    obs, _ = env.reset(seed=a.seed)
    rng = np.random.default_rng(a.seed)
    env.action_space.seed(a.seed)
    print(f"action space {env.action_space.shape}, obs {obs.shape}, "
          f"control dt {env.dt * 1000:.0f} ms, dofs {sim.model.nv}")

    cv2 = None
    if a.tactile is not None:
        try:
            import cv2
        except ImportError:
            print("pip install opencv-python to see the tactile view; continuing without")

    action = np.zeros(env.action_space.shape)
    target = np.zeros_like(action)
    next_switch, t_episode = 0.0, 0.0
    ret = 0.0

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = sim.head_id
        viewer.cam.distance, viewer.cam.elevation = 2.2, -30

        while viewer.is_running():
            tic = time.time()

            if a.mode == "raw":
                action = env.action_space.sample() * a.scale
            else:
                if sim.time >= next_switch:
                    target = rng.uniform(-1, 1, action.shape) * a.scale
                    next_switch = sim.time + a.hold
                action += a.smoothing * (target - action)

            obs, r, term, trunc, info = env.step(action)
            ret += r
            t_episode += env.dt

            if term or t_episode >= a.episode:
                print(f"episode return {ret:.2f}, COM {np.round(info['com'], 2)}")
                obs, _ = env.reset()
                action[:] = 0
                ret, t_episode, next_switch = 0.0, 0.0, 0.0

            viewer.sync()

            if cv2 is not None and a.tactile in sim.tactile:
                t = sim.tactile[a.tactile]
                img = np.hstack([t.marker_image(sim.data, camera=c) for c in ("ring", "pod")])
                cv2.imshow(f"module {a.tactile} tactile (ring | pod)", img)
                cv2.waitKey(1)

            sleep = env.dt - (time.time() - tic)   # run at real time if we can
            if sleep > 0:
                time.sleep(sleep)

    env.close()


if __name__ == "__main__":
    main()
