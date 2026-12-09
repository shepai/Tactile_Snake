"""Preview the procedural terrains with the snake at its spawn (no MuJoCo).

    python examples/render_terrains.py                  # docs/terrains.png, docs/course.png
    python examples/render_terrains.py --difficulty 1.0 --seed 3
"""
import argparse
import math  # noqa: F401
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
import numpy as np                                     # noqa: E402
from matplotlib.colors import LightSource             # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_preview import BG, Rz, draw_snake          # noqa: E402

from softsnake import SnakeConfig                      # noqa: E402
from softsnake.builder import _ModuleTemplate          # noqa: E402
from softsnake.terrain import COLOURS, TERRAINS, build_terrain   # noqa: E402

BOX_FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]


def rgba(name, alpha=None):
    c = [float(v) for v in COLOURS[name].split()]
    if alpha is not None:
        c[3] = alpha
    return tuple(c)


def draw_terrain(ax, T, ls, x_range):
    light = np.array([0.3, -0.4, 0.85])
    light /= np.linalg.norm(light)
    polys, cols = [], []
    for p in T.prims:
        if p.pos[0] < x_range[0] - 1 or p.pos[0] > x_range[1] + 1:
            continue
        if p.kind == "box":
            sx, sy, sz = p.size
            corners = np.array([[i * sx, j * sy, k * sz] for i in (-1, 1) for j in (-1, 1)
                                for k in (-1, 1)]) @ p.R.T + p.pos
            for f in BOX_FACES:
                P = corners[f]
                n = np.cross(P[1] - P[0], P[2] - P[0])
                n /= np.linalg.norm(n) + 1e-12
                shade = 0.55 + 0.45 * abs(n @ light)
                c = np.array(rgba(p.colour, 0.28 if p.tag == "pipe" else None))
                c[:3] *= shade
                polys.append(P)
                cols.append(tuple(c))
        elif p.kind == "cylinder":
            r, h = p.size
            t, z = np.meshgrid(np.linspace(0, 2 * np.pi, 24), [-h, h])
            P = np.stack([r * np.cos(t), r * np.sin(t), z], -1) @ p.R.T + p.pos
            ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], color=rgba(p.colour), shade=True,
                            lightsource=ls, linewidth=0)
    if polys:
        ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.15),
                                             linewidths=0.2))
    for h in T.hfields:
        nr, nc = h.data.shape
        x = np.linspace(h.pos[0] - h.half_x, h.pos[0] + h.half_x, nc)
        y = np.linspace(h.pos[1] - h.half_y, h.pos[1] + h.half_y, nr)
        X, Y = np.meshgrid(x, y)
        Z = h.pos[2] + h.height * h.data
        ax.plot_surface(X, Y, Z, color=rgba("concrete"), shade=True, lightsource=ls,
                        linewidth=0, rstride=2, cstride=2)
    # route and goal
    ax.plot(*T.path[:, :2].T, T.path[:, 2] + 0.003, color="#39d353", lw=1.2, ls="--")
    q = np.linspace(0, 2 * np.pi, 40)
    g = T.goal
    ax.plot(g[0] + T.goal_radius * np.cos(q), g[1] + T.goal_radius * np.sin(q),
            np.full_like(q, g[2] + 0.003), color="#39d353", lw=2)


def render_panel(T, cfg, elev=28, azim=-60, size=10, dpi=100):
    tmpl = _ModuleTemplate(cfg.module)
    fig = plt.figure(figsize=(size, size), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d", facecolor=BG)
    ls = LightSource(azdeg=300, altdeg=55)
    z0 = cfg.module.shoulder_radius + 0.003
    bends = np.zeros((cfg.n_modules, 3))
    pts = draw_snake(ax, cfg, tmpl, bends, np.eye(3), np.array([0, 0, z0]), ls)
    x0 = pts[:, 0].min() - 0.1
    x1 = T.path[-1, 0] + T.goal_radius + 0.1
    draw_terrain(ax, T, ls, (x0, x1))
    ys = np.concatenate([T.path[:, 1], [-0.75, 0.75]])
    lo = np.array([x0, ys.min() - 0.1, 0.0])
    hi = np.array([x1, ys.max() + 0.1, max(0.25, T.path[:, 2].max() + 0.1)])
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=1.0)
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    bg = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)])
    mask = np.abs(img.astype(int) - bg).sum(-1) > 30
    r, c = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    return img[max(r[0] - 10, 0):r[-1] + 10, max(c[0] - 10, 0):c[-1] + 10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs")
    ap.add_argument("--difficulty", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--modules", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = SnakeConfig(n_modules=a.modules)
    behind = cfg.n_modules * cfg.module.pitch + cfg.tail_length + 0.3
    names = [n for n in TERRAINS if n not in ("course", "open")]
    fig, axs = plt.subplots(3, 2, figsize=(16, 15), facecolor=BG)
    for ax, name in zip(axs.ravel(), names):
        T = build_terrain(name, a.difficulty, a.seed, width=1.4, behind=behind)
        ax.imshow(render_panel(T, cfg))
        ax.set_title(f"{name}  (difficulty {a.difficulty:.1f}, route {T.length - T.start_s:.1f} m)",
                     color="w", fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "terrains.png"), dpi=90, facecolor=BG)
    plt.close(fig)

    T = build_terrain("course", a.difficulty, a.seed, width=1.4, behind=behind)
    img = render_panel(T, cfg, elev=35, azim=-70, size=22)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(18, 18 * h / w + 0.8), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, h / (h + 0.8 / 18 * w)])
    ax.imshow(img)
    ax.axis("off")
    segs = " > ".join(s[0] for s in T.segments if s[0] not in ("start", "finish"))
    fig.text(0.01, 0.97, f"course, difficulty {a.difficulty:.1f}: {segs}  "
             f"({T.length - T.start_s:.1f} m)", color="w", fontsize=13, va="top")
    plt.savefig(os.path.join(a.out, "course.png"), dpi=90, facecolor=BG)
    plt.close(fig)
    print(f"wrote {a.out}/terrains.png and {a.out}/course.png")


if __name__ == "__main__":
    main()
