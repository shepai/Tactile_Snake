"""Indenter press test on one module - the sim equivalent of a rig calibration.

Presses a mocap sphere into the top of a module's skin at several positions
along the bulb and several depths, and saves:
  press_out/press_<pos>_<depth>.png   synthetic fisheye marker image
  press_out/render_<pos>.png          MuJoCo render from the internal camera
  press_out/press_data.npz            depths, indentation, displacement,
                                      marker pixels, contact forces

    python examples/press_test.py --module 2
"""
import argparse
import os

import numpy as np

from softsnake import SceneConfig, SnakeConfig, SoftSnake
from softsnake.utils import save_png, tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", type=int, default=2)
    ap.add_argument("--modules", type=int, default=4)
    ap.add_argument("--max-depth", type=float, default=0.008)
    ap.add_argument("--out", default="press_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    snake = SoftSnake(SnakeConfig(n_modules=a.modules), SceneConfig(indenter=True))
    snake.reset(settle=0.5)
    tac = snake.tactile[a.module]
    mod = snake.config.module
    r_ind = snake.scene.indenter_radius
    dt = snake.model.opt.timestep

    import mujoco
    renderer = mujoco.Renderer(snake.model, 240, 320)

    rows, imgs = [], []
    offsets = np.linspace(-0.6, 0.6, 5) * mod.bulb_half_length  # along the bulb
    depths = np.linspace(0, a.max_depth, 5)
    for oi, dx in enumerate(offsets):
        c = snake.bulb_center(a.module)
        top = c[2] + mod.bulb_radius * np.sqrt(max(0.0, 1 - (dx / mod.bulb_half_length) ** 2))
        x = c[0] + dx
        # approach from above
        for z in np.linspace(top + r_ind + 0.03, top + r_ind, 30):
            snake.move_indenter([x, c[1], z])
            snake.step(int(0.01 / dt))
        for di, d in enumerate(depths):
            z0 = snake.data.mocap_pos[snake._mocap][2]
            for z in np.linspace(z0, top + r_ind - d, 20):   # slow press
                snake.move_indenter([x, c[1], z])
                snake.step(int(0.005 / dt))
            snake.step(int(0.2 / dt))                       # settle
            img = tac.marker_image(snake.data)
            uv, vis = tac.marker_pixels(snake.data)
            f = tac.contact_forces(snake.model, snake.data)
            rows.append(dict(offset=dx, depth=d, indentation=tac.indentation(snake.data),
                             displacement=tac.displacement(snake.data), uv=uv,
                             visible=vis, forces=f))
            imgs.append(img)
            save_png(os.path.join(a.out, f"press_{oi}_{di}.png"), img)
            print(f"offset {1000 * dx:+6.1f} mm  depth {1000 * d:4.1f} mm  "
                  f"force {f.sum():5.2f} N  max indent {1000 * rows[-1]['indentation'].max():5.2f} mm")
        save_png(os.path.join(a.out, f"render_{oi}.png"), tac.render(renderer, snake.data))
        snake.park_indenter()
        snake.step(int(0.3 / dt))

    save_png(os.path.join(a.out, "press_grid.png"), tile(imgs, cols=len(depths)))
    np.savez(os.path.join(a.out, "press_data.npz"),
             **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(f"saved to {a.out}/  (press_grid.png: rows = position, cols = depth)")


if __name__ == "__main__":
    main()
