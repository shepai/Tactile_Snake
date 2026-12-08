"""Indenter press test on one module: the sim version of a rig calibration.

Presses a mocap sphere into the top of a module's skin at several positions
along the body and several depths, and saves:
  press_out/press_<pos>_<depth>_<cam>.png  synthetic fisheye marker images
  press_out/render_<pos>.png               MuJoCo render from the ring camera
  press_out/press_data.npz                 depths, indentation, displacement,
                                           marker pixels, contact forces

Compare the force-vs-depth numbers with the tpu_coupon kitchen-scale test
and adjust MATERIALS["tpu85a"]["tile_k"] (or SkinConfig.normal_stiffness).

    python examples/press_test.py --module 1
    python examples/press_test.py --material tpu70a
"""
import argparse
import os

import numpy as np

from softsnake import SceneConfig, SnakeConfig, SoftSnake
from softsnake.utils import save_png, tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", type=int, default=1)
    ap.add_argument("--modules", type=int, default=3)
    ap.add_argument("--material", default="tpu85a")
    ap.add_argument("--max-depth", type=float, default=0.003)
    ap.add_argument("--out", default="press_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = SnakeConfig(n_modules=a.modules)
    cfg.module.material = a.material
    snake = SoftSnake(cfg, SceneConfig(indenter=True))
    snake.reset(settle=0.5)
    tac = snake.tactile[a.module]
    g = snake.geometry
    r_ind = snake.scene.indenter_radius
    dt = snake.model.opt.timestep

    import mujoco
    renderer = mujoco.Renderer(snake.model, 240, 320)

    rows, imgs = [], []
    positions = np.linspace(0.2, 0.8, 5) * g.L          # along the body
    depths = np.linspace(0, a.max_depth, 5)
    for oi, bz in enumerate(positions):
        top = snake.body_point(a.module, bz, 90.0, float(g.r_outer(bz)))
        x, y, z_top = top
        for z in np.linspace(z_top + r_ind + 0.03, z_top + r_ind, 30):   # approach
            snake.move_indenter([x, y, z])
            snake.step(int(0.01 / dt))
        for di, d in enumerate(depths):
            z0 = snake.data.mocap_pos[snake._mocap][2]
            for z in np.linspace(z0, z_top + r_ind - d, 20):              # slow press
                snake.move_indenter([x, y, z])
                snake.step(int(0.005 / dt))
            snake.step(int(0.2 / dt))                                      # settle
            f = tac.contact_forces(snake.model, snake.data)
            rec = dict(bz=bz, depth=d, indentation=tac.indentation(snake.data),
                       displacement=tac.displacement(snake.data), forces=f)
            for cam in tac.cameras:
                uv, vis = tac.marker_pixels(snake.data, camera=cam)
                rec[f"uv_{cam}"], rec[f"visible_{cam}"] = uv, vis
                img = tac.marker_image(snake.data, camera=cam)
                save_png(os.path.join(a.out, f"press_{oi}_{di}_{cam}.png"), img)
                if cam == "ring":
                    imgs.append(img)
            rows.append(rec)
            print(f"bz {1000 * bz:5.1f} mm  depth {1000 * d:4.1f} mm  "
                  f"force {f.sum():5.2f} N  max indent {1000 * rec['indentation'].max():5.2f} mm")
        save_png(os.path.join(a.out, f"render_{oi}.png"),
                 tac.render(renderer, snake.data, camera="ring"))
        snake.park_indenter()
        snake.step(int(0.3 / dt))

    save_png(os.path.join(a.out, "press_grid.png"), tile(imgs, cols=len(depths)))
    np.savez(os.path.join(a.out, "press_data.npz"),
             **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(f"saved to {a.out}/  (press_grid.png: rows = position, cols = depth, ring camera)")


if __name__ == "__main__":
    main()
