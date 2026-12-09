"""Simulation tests (need mujoco installed)."""
import os

import numpy as np
import pytest

from softsnake import SceneConfig, SnakeConfig, preset

mujoco = pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def snake():
    from softsnake import SoftSnake
    s = SoftSnake(SnakeConfig(n_modules=3), SceneConfig())
    s.reset(settle=0.5)
    return s


def test_compiles_and_rests(snake):
    m = snake.model
    assert m.nu == 3 * 4
    assert np.all(np.isfinite(snake.data.qpos))
    # straight and at rest length: pretension balances the spring preload
    b = snake.bend_state()
    assert np.abs(b[:, :2]).max() < 0.03
    assert np.abs(b[:, 2]).max() < 0.0015
    ten = snake.tendon_tensions()
    assert np.all(ten > 1.0) and np.all(ten < 15.0), ten     # ~6.5 N pretension
    # resting on the floor: the skin is the outermost surface (v0.5), so the
    # bottom tiles carry load and the top tiles see nothing
    for i, t in snake.tactile.items():
        f = t.contact_forces(m, snake.data)
        low = t.layout.normals[:, 2] < -0.5
        assert f[low].sum() > 0.2, i
        assert f[t.layout.normals[:, 2] > 0.5].sum() == 0.0
        ind = t.indentation(snake.data)
        assert ind[low].mean() > ind[~low].mean()


def test_camera_views(snake):
    t = snake.tactile[0]
    for cam in ("ring", "pod"):
        uv, vis = t.marker_pixels(snake.data, camera=cam)
        assert vis.mean() > 0.95, cam
        assert t.marker_image(snake.data, camera=cam).max() == 255


def test_bend_follows_command():
    from softsnake import SoftSnake
    s = SoftSnake(SnakeConfig(n_modules=2), SceneConfig(indenter=False))
    s.reset(settle=0.3)
    s.set_targets({"pan": np.array([0.3, 0.0]), "tilt": np.array([0.0, -0.2])})
    s.step(int(1.5 / s.model.opt.timestep))
    b = s.bend_state()
    assert b[0, 0] > 0.15 and abs(b[0, 1]) < 0.1, b
    assert b[1, 1] < -0.1 and abs(b[1, 0]) < 0.1, b
    # encoders reached the target, tendons on the inside of the bend pull harder
    assert np.allclose(s.spool_angles(), s.spool_targets(), atol=1e-3)
    ten = s.tendon_tensions()
    yz = s.geometry.tendon_yz()
    inside0 = yz[:, 0] < 0          # + pan shortens the -y tendons
    assert ten[0, inside0].mean() > ten[0, ~inside0].mean()
    # compression shortens the body
    s.set_targets(np.array([[0, 0, 0.006], [0, 0, 0.0]]))
    s.step(int(1.5 / s.model.opt.timestep))
    assert s.bend_state()[0, 2] > 0.003


def test_indenter_press(snake):
    snake.reset(settle=0.3)
    t = snake.tactile[1]
    g = snake.geometry
    bz = 0.5 * g.L
    top = snake.body_point(1, bz, 90.0, float(g.r_outer(bz)))
    r = snake.scene.indenter_radius
    dt = snake.model.opt.timestep
    for z in np.linspace(top[2] + r + 0.02, top[2] + r - 0.003, 60):
        snake.move_indenter([top[0], top[1], z])
        snake.step(int(0.005 / dt))
    snake.step(int(0.2 / dt))
    ind = t.indentation(snake.data)
    top_tiles = t.layout.normals[:, 2] > 0.6
    assert ind[top_tiles].max() > 0.0005
    assert t.contact_forces(snake.model, snake.data)[top_tiles].sum() > 0.5
    snake.park_indenter()


def test_gait_runs(snake):
    snake.reset()
    snake.run_gait(preset("sidewinding"), 2.0)
    assert np.all(np.isfinite(snake.data.qpos))
    q = snake.bend_state()
    assert np.abs(q[:, 0]).max() > 0.05


def test_env_steps():
    gym = pytest.importorskip("gymnasium")
    from softsnake.env import SoftSnakeEnv
    for mode in ("bend", "spool"):
        env = SoftSnakeEnv(SnakeConfig(n_modules=2, sensorised=[0]), max_steps=5,
                           action_mode=mode)
        obs, _ = env.reset(seed=0)
        assert env.observation_space.shape == obs.shape
        for _ in range(5):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            assert np.isfinite(r) and not term
        assert trunc
        env.close()


@pytest.mark.parametrize("terrain", ["stairs", "pipe", "rough", "course"])
def test_task_envs(terrain):
    pytest.importorskip("gymnasium")
    from softsnake.tasks import SoftSnakeTaskEnv
    env = SoftSnakeTaskEnv(terrain, difficulty=0.5, config=SnakeConfig(n_modules=2, sensorised=[0]),
                           obs_parts=("encoders", "tension", "head_imu", "tactile", "command",
                                      "route_ahead"))
    obs, info = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    assert info["fraction"] == pytest.approx(0.0, abs=0.05) and info["segment"] == "start"
    # spawned on the floor, straight, not off the route
    assert abs(env.sim.head_position()[2] - 0.045) < 0.02
    for _ in range(10):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(r) and not info["off_route"]
    cmd = obs[-9:-6]                     # "command": heading to the route ahead
    assert cmd[0] > 0.8                  # the route is straight ahead at the start
    env.close()


def test_task_curriculum_and_rebuild():
    pytest.importorskip("gymnasium")
    from softsnake.tasks import SoftSnakeTaskEnv
    env = SoftSnakeTaskEnv("stairs", difficulty=0.2, config=SnakeConfig(n_modules=2, sensorised=[]),
                           rebuild_every=2, curriculum=True, curriculum_window=2)
    env.reset(seed=0)
    first = env.terrain
    env._end_episode(True)
    env._end_episode(True)
    env.reset()
    env.reset()
    assert env.difficulty == pytest.approx(0.3)
    assert env.terrain is not first


def test_task_video(tmp_path):
    pytest.importorskip("gymnasium")
    from softsnake.tasks import SoftSnakeTaskEnv
    from softsnake.video import record_episode, write_video
    env = SoftSnakeTaskEnv("stairs", difficulty=0.2, config=SnakeConfig(n_modules=2, sensorised=[0]),
                           render_mode="rgb_array", render_size=(240, 320))
    try:
        env.reset(seed=0)
        env.render()
    except Exception as e:          # no OpenGL on this machine (try MUJOCO_GL=egl / osmesa)
        pytest.skip(f"cannot render: {e}")
    frames, st = record_episode(env, lambda o: np.zeros(env.action_space.shape), max_seconds=0.5)
    assert frames[0].shape == (240, 320, 3) and frames[0].std() > 1
    assert os.path.getsize(write_video(frames, str(tmp_path / "v.mp4"))) > 0
    env.close()
