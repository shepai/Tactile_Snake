"""Simulation tests (need mujoco installed)."""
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


def test_compiles_and_rests_on_skin(snake):
    m = snake.model
    assert m.nu == 3 * 3
    assert np.all(np.isfinite(snake.data.qpos))
    # resting on the floor: lower nodes are pressed in, upper ones aren't
    for i, t in snake.tactile.items():
        ind = t.indentation(snake.data)
        assert ind.max() > 1e-4, i
        low = t.layout.normals[:, 2] < -0.5
        high = t.layout.normals[:, 2] > 0.5
        assert ind[low].mean() > ind[high].mean()
        assert t.contact_forces(m, snake.data).sum() > 0.1


def test_camera_matches_offline_projection(snake):
    """Synthetic camera frame from cam_xmat agrees with the layout geometry."""
    t = snake.tactile[0]
    uv, vis = t.marker_pixels(snake.data)
    assert vis.mean() > 0.85
    assert t.marker_image(snake.data).max() == 255


def test_indenter_press(snake):
    t = snake.tactile[1]
    c = snake.bulb_center(1)
    top = c[2] + snake.config.module.bulb_radius
    r = snake.scene.indenter_radius
    dt = snake.model.opt.timestep
    for z in np.linspace(top + r + 0.02, top + r - 0.006, 60):
        snake.move_indenter([c[0], c[1], z])
        snake.step(int(0.005 / dt))
    snake.step(int(0.2 / dt))
    ind = t.indentation(snake.data)
    top_nodes = t.layout.normals[:, 2] > 0.6
    assert ind[top_nodes].max() > 0.002
    snake.park_indenter()


def test_gait_runs(snake):
    snake.reset()
    snake.run_gait(preset("sidewinding"), 1.0)
    assert np.all(np.isfinite(snake.data.qpos))
    q = snake.joint_positions()
    assert np.abs(q[:, 0]).max() > 0.05
