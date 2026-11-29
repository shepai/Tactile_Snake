"""Command line entry point.

    python -m softsnake                         # viewer, sidewinding, flat floor
    python -m softsnake --gait lateral --terrain pegs
    python -m softsnake --export snake.xml      # just write the MJCF
    python -m softsnake --headless 5 --out run  # no viewer; saves tactile PNGs
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from .builder import build_mjcf
from .config import SceneConfig, SnakeConfig
from .gaits import KINDS, preset


def parse():
    p = argparse.ArgumentParser(prog="softsnake")
    p.add_argument("--modules", type=int, default=6)
    p.add_argument("--rings", type=int, default=None, help="marker rings per module")
    p.add_argument("--per-ring", type=int, default=None, help="markers per ring")
    p.add_argument("--shear", action="store_true", help="add tangential skin DoFs")
    p.add_argument("--sensorised", type=str, default=None,
                   help="comma list of module indices with soft skin (default all)")
    p.add_argument("--gait", choices=KINDS, default="sidewinding")
    p.add_argument("--freq", type=float, default=None)
    p.add_argument("--terrain", choices=["flat", "pegs", "rubble", "texture"], default="flat")
    p.add_argument("--export", type=str, default=None, help="write MJCF and exit")
    p.add_argument("--headless", type=float, default=None, help="simulate N seconds, no viewer")
    p.add_argument("--out", type=str, default="softsnake_out")
    return p.parse_args()


def make_configs(a):
    cfg = SnakeConfig(n_modules=a.modules)
    if a.rings:
        cfg.module.skin.rings = a.rings
    if a.per_ring:
        cfg.module.skin.nodes_per_ring = a.per_ring
    cfg.module.skin.shear = a.shear
    if a.sensorised:
        cfg.sensorised = [int(s) for s in a.sensorised.split(",") if s.strip()]
    return cfg, SceneConfig(terrain=a.terrain)


def main():
    a = parse()
    cfg, scene = make_configs(a)
    if a.export:
        xml, _ = build_mjcf(cfg, scene)
        with open(a.export, "w") as f:
            f.write(xml)
        print(f"wrote {a.export}")
        return

    from .sim import SoftSnake
    from .utils import save_png, tile

    snake = SoftSnake(cfg, scene)
    m = snake.model
    print(f"bodies {m.nbody}  dofs {m.nv}  tendons {m.ntendon}  actuators {m.nu}  "
          f"geoms {m.ngeom}")
    gait = preset(a.gait, **({"frequency": a.freq} if a.freq else {}))
    snake.reset()

    if a.headless is not None:
        os.makedirs(a.out, exist_ok=True)
        p0 = snake.com()
        t0 = time.time()
        snake.run_gait(gait, a.headless)
        wall = time.time() - t0
        p1 = snake.com()
        print(f"sim {a.headless:.1f}s in {wall:.1f}s wall ({a.headless / wall:.2f}x realtime)")
        print(f"COM moved {np.round(p1 - p0, 3)} m")
        imgs = snake.tactile_images()
        if imgs:
            save_png(os.path.join(a.out, "tactile_markers.png"),
                     tile(list(imgs.values()), cols=3))
            for i, f in snake.contact_forces().items():
                ind = snake.tactile[i].indentation(snake.data)
                print(f"module {i}: contact force {f.sum():6.2f} N, "
                      f"max indentation {1000 * ind.max():5.2f} mm")
            print(f"saved {a.out}/tactile_markers.png")
        return

    import mujoco.viewer
    k = max(1, int(round(0.02 / m.opt.timestep)))
    with mujoco.viewer.launch_passive(m, snake.data) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = snake.head_id
        v.cam.distance = 1.8
        while v.is_running():
            tic = time.time()
            snake.set_targets(gait(snake.time, snake.n_modules))
            snake.step(k)
            v.sync()
            dt = k * m.opt.timestep - (time.time() - tic)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
