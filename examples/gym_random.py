"""Smoke-test the Gymnasium env with random actions (needs gymnasium)."""
import gymnasium as gym
import numpy as np

import softsnake.env  # noqa: F401  (registers SoftSnake-v1)
from softsnake import SnakeConfig

env = gym.make("SoftSnake-v1", config=SnakeConfig(n_modules=4), max_steps=200)
obs, _ = env.reset(seed=0)
print("obs", obs.shape, "act", env.action_space.shape)
ret = 0.0
for _ in range(200):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    ret += r
    if term or trunc:
        break
print(f"return {ret:.3f}, final COM {np.round(info['com'], 3)}, "
      f"peak tension {info['tension'].max():.1f} N")
env.close()
