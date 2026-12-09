"""Train PPO on a terrain task with Stable-Baselines3.

    pip install -e ".[rl]"            # stable-baselines3, tqdm, imageio-ffmpeg, tensorboard
    python examples/train_ppo.py --terrain stairs --envs 8 --steps 5e6
    python examples/train_ppo.py --terrain pipe --video-every 50000 --video-seconds 30
    tensorboard --logdir runs

Each run gets its own folder:

    runs/ppo_stairs_20261209-2100/
        PPO_1/                  TensorBoard logs (rewards, losses, task/*, video/*)
        checkpoints/            model + VecNormalize every --save-every steps
        videos/step_0000000000.mp4, step_0000100000.mp4, ...
        videos/videos.csv       progress / success / difficulty of each video
        final.zip, vecnormalize.pkl

A video of the current policy is recorded at the start, every
--video-every timesteps, and at the end. Each is a deterministic run on a
fixed seed, at the current curriculum difficulty, showing the skin cameras of
the sensorised modules. A progress bar (tqdm) shows steps/s, ETA, return,
success rate, route progress and difficulty.

Defaults keep it affordable: 4 modules with the skin on modules 0 and 1 only,
a curriculum starting at difficulty 0.1, and the "command" heading in the
observation. Each training env is a separate process; videos render in the
main process. On a headless machine this script sets MUJOCO_GL=egl unless
you set it yourself (osmesa also works, more slowly).
"""
import argparse
import os
import sys
import time

if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    os.environ["MUJOCO_GL"] = "egl"

from stable_baselines3 import PPO                                    # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback   # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize  # noqa: E402

from softsnake import SnakeConfig                                    # noqa: E402


def env_kwargs(a, rank=0):
    sens = [int(i) for i in a.sensorised.split(",") if i != ""]
    return dict(terrain=a.terrain, difficulty=a.difficulty, seed=1000 * rank,
                config=SnakeConfig(n_modules=a.modules, sensorised=sens),
                max_steps=a.max_steps, tactile_obs=a.tactile)


def make_env(rank, a):
    def _f():
        from softsnake.tasks import SoftSnakeTaskEnv
        return SoftSnakeTaskEnv(curriculum=not a.no_curriculum, **env_kwargs(a, rank))
    return _f


def make_video_env(a):
    def _f():
        from softsnake.tasks import SoftSnakeTaskEnv
        h, w = (int(v) for v in a.video_size.split("x"))
        kw = env_kwargs(a, rank=0)
        kw.update(seed=a.video_seed, max_steps=int(a.video_seconds / 0.02) + 1)
        return SoftSnakeTaskEnv(curriculum=False, rebuild_every=0, stall_time=None,
                                spawn_yaw_noise=0.0, spawn_y_noise=0.0,
                                friction_noise=0.0, motor_speed_noise=0.0,
                                render_mode="rgb_array", render_size=(h, w),
                                render_camera=dict(distance=a.video_distance), **kw)
    return _f


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--terrain", default="stairs")
    ap.add_argument("--difficulty", type=float, default=0.1)
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--modules", type=int, default=4)
    ap.add_argument("--sensorised", default="0,1")
    ap.add_argument("--tactile", default="indentation",
                    choices=["indentation", "displacement", "markers", "none"])
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--steps", type=float, default=5e6)
    ap.add_argument("--max-steps", type=int, default=3000, help="per episode (60 s)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--name", default=None, help="run folder name (default: ppo_<terrain>_<time>)")
    ap.add_argument("--save-every", type=float, default=2e5, help="checkpoint every N timesteps")
    # videos
    ap.add_argument("--video-every", type=float, default=1e5, help="timesteps between videos (0 = off)")
    ap.add_argument("--video-seconds", type=float, default=20.0, help="max length of each video")
    ap.add_argument("--video-fps", type=float, default=25.0)
    ap.add_argument("--video-size", default="480x640", help="HxW")
    ap.add_argument("--video-distance", type=float, default=2.0, help="camera distance [m]")
    ap.add_argument("--video-seed", type=int, default=12345, help="terrain / spawn seed of the video env")
    ap.add_argument("--video-format", default="mp4", choices=["mp4", "gif"])
    ap.add_argument("--no-video-tactile", action="store_true", help="hide the skin camera strip")
    # output
    ap.add_argument("--no-progress", action="store_true", help="no progress bar")
    ap.add_argument("--verbose", type=int, default=0, help="SB3 log tables (1) or quiet (0)")
    a = ap.parse_args()

    from softsnake.training import ProgressCallback, VideoCallback

    run = a.name or f"ppo_{a.terrain}_{time.strftime('%Y%m%d-%H%M')}"
    run_dir = os.path.join(a.out, run)
    os.makedirs(run_dir, exist_ok=True)
    total = int(a.steps)

    venv = SubprocVecEnv([make_env(i, a) for i in range(a.envs)])
    venv = VecNormalize(VecMonitor(venv), norm_obs=True, norm_reward=True)
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, n_epochs=5,
                learning_rate=3e-4, gamma=0.995, gae_lambda=0.95, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[256, 256]), verbose=a.verbose,
                tensorboard_log=run_dir)

    callbacks = [CheckpointCallback(save_freq=max(1, int(a.save_every) // a.envs),
                                    save_path=os.path.join(run_dir, "checkpoints"),
                                    save_vecnormalize=True)]
    progress = None
    if not a.no_progress:
        progress = ProgressCallback(total)
        callbacks.append(progress)
    if a.video_every > 0:
        callbacks.append(VideoCallback(make_video_env(a), every=int(a.video_every),
                                       video_dir=os.path.join(run_dir, "videos"),
                                       max_seconds=a.video_seconds, fps=a.video_fps,
                                       tactile=not a.no_video_tactile,
                                       ext="." + a.video_format, progress=progress))
    print(f"run folder: {run_dir}")
    model.learn(total_timesteps=total, callback=callbacks)
    model.save(os.path.join(run_dir, "final"))
    venv.save(os.path.join(run_dir, "vecnormalize.pkl"))
    venv.close()
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
