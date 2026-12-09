"""Video helpers (need imageio or Pillow; no mujoco)."""
import os

import numpy as np
import pytest

from softsnake.video import annotate, record_episode, tactile_strip, write_video

PIL = pytest.importorskip("PIL")


def frames(n=12, h=61, w=81):
    return [np.full((h, w, 3), 10 * k, np.uint8) for k in range(n)]


def test_write_gif(tmp_path):
    p = write_video(frames(), str(tmp_path / "v.gif"), fps=10)
    assert p.endswith(".gif") and os.path.getsize(p) > 0


def test_write_mp4_or_fallback(tmp_path):
    p = write_video(frames(), str(tmp_path / "sub" / "v.mp4"), fps=10)
    assert os.path.exists(p) and os.path.getsize(p) > 0
    assert p.endswith((".mp4", ".gif"))
    with pytest.raises(ValueError):
        write_video([], str(tmp_path / "x.mp4"))


def test_overlays_keep_shape():
    f = np.zeros((120, 200, 3), np.uint8)
    a = annotate(f, ["step 1,000", "progress 1.00/3.00 m"])
    assert a.shape == f.shape and a[:20, :60].any()
    t = tactile_strip(f, [np.full((240, 240), 255, np.uint8)] * 3, size=40, labels=["m0", "m1", "m2"])
    assert t.shape == f.shape and t[-30:, -40:].mean() > 100


class DummyEnv:
    dt = 0.02

    def __init__(self, n=30):
        self.n, self.k = n, 0

    def reset(self, seed=None):
        self.k = 0
        return np.zeros(3), {"progress": 0.0, "route_length": 2.0}

    def step(self, a):
        self.k += 1
        done = self.k >= self.n
        return np.zeros(3), 1.0, done, False, {"progress": 0.05 * self.k, "route_length": 2.0,
                                               "success": done, "segment": "stairs"}

    def render(self):
        return np.zeros((40, 64, 3), np.uint8)


def test_record_episode():
    env = DummyEnv(30)
    fr, st = record_episode(env, lambda o: np.zeros(1), max_seconds=10, fps=25, label="x")
    # 1 initial + every 2nd of 30 steps + 1 s hold of the last frame
    assert len(fr) == 1 + 15 + 25
    assert st["success"] and st["ending"] == "success" and st["steps"] == 30
    assert st["progress"] == pytest.approx(1.5) and st["ret"] == pytest.approx(30)
    fr, st = record_episode(DummyEnv(1000), lambda o: 0, max_seconds=1.0, fps=25)
    assert st["steps"] == 50 and st["ending"] == "time limit"
