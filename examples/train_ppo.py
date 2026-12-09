"""Train PPO on a terrain task with Stable-Baselines3 (pip install stable-baselines3).

    python examples/train_ppo.py --terrain stairs --envs 8 --steps 5e6
    tensorboard --logdir runs

Defaults keep it affordable: 4 modules with the skin on modules 0 and 1 only
(360 tiles each), a curriculum starting at difficulty 0.1, and the "command"
heading in the observation. Each env is a separate process.
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from softsnake import SnakeConfig


def make_env(rank, a):
    def _f():
        from softsnake.tasks import SoftSnakeTaskEnv
        sens = [int(i) for i in a.sensorised.split(",") if i != ""]
        return SoftSnakeTaskEnv(a.terrain, difficulty=a.difficulty, seed=1000 * rank,
                                config=SnakeConfig(n_modules=a.modules, sensorised=sens),
                                curriculum=not a.no_curriculum, max_steps=a.max_steps,
                                tactile_obs=a.tactile)
    return _f


def main():
    ap = argparse.ArgumentParser()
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
    a = ap.parse_args()

    venv = SubprocVecEnv([make_env(i, a) for i in range(a.envs)])
    venv = VecNormalize(VecMonitor(venv), norm_obs=True, norm_reward=True)
    name = f"ppo_{a.terrain}"
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, n_epochs=5,
                learning_rate=3e-4, gamma=0.995, gae_lambda=0.95, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[256, 256]), verbose=1,
                tensorboard_log=a.out)
    ckpt = CheckpointCallback(save_freq=max(1, 200_000 // a.envs),
                              save_path=os.path.join(a.out, name), save_vecnormalize=True)
    model.learn(total_timesteps=int(a.steps), callback=ckpt, tb_log_name=name)
    model.save(os.path.join(a.out, name, "final"))
    venv.save(os.path.join(a.out, name, "vecnormalize.pkl"))


if __name__ == "__main__":
    main()
