"""Matplotlib preview of the snake and one module (no MuJoCo needed).

    python examples/render_preview.py                 # docs/snake_render.png,
                                                      # docs/module_cutaway_tactile.png,
                                                      # docs/large_snake.png
    python examples/render_preview.py --large 24      # longer snake

Uses the same geometry and station chain as the MJCF builder, posed with the
constant-curvature split the joints use (each gap takes 1/n of the bend).
"""
import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LightSource             # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from softsnake import SnakeConfig, preset             # noqa: E402
from softsnake.builder import _ModuleTemplate         # noqa: E402
from softsnake.geometry import camera_rotation        # noqa: E402
from softsnake.tactile import project_points, splat_dots  # noqa: E402

BG = "#14181d"
PETG, TPU, FOLD = "#d39a34", "#2b2c30", "#55575c"


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def station_poses(T, R0, p0, pan, tilt, comp):
    """World (R, p) of every station frame of one module."""
    n = T.mod.body.n_gaps
    R, p, out = R0.copy(), p0.copy(), []
    for j in range(len(T.stations)):
        if j > 0:
            p = p + R @ np.array([T.frame_x[j] - T.frame_x[j - 1], 0, 0])
            R = R @ Rz(pan / n) @ Ry(tilt / n)
            p = p + R @ np.array([comp / n, 0, 0])
        out.append((R.copy(), p.copy()))
    return out


def to_world(T, poses, j, pts):
    R, p = poses[j]
    return (np.asarray(pts) - [T.frame_x[j], 0, 0]) @ R.T + p


def tile_triangles(T, shrink=0.8):
    """Lattice triangle vertices per tile on the outer surface, module frame.
    Laid out on the printed lattice, then scaled onto the (compressed) body."""
    g, sk, tl = T.geo, T.mod.skin, T.tiles
    dA = 360.0 / sk.columns
    S = sk.tile_side
    k_z = g.L / g.printed_length
    tris = []
    for n in range(tl.n):
        k, az, zc = tl.column[n], tl.az[n], tl.bz[n] / k_z
        frac = round((az / dA - k) * 3)               # 1: edge on column k, 2: on k+1
        edge, apex = (k, k + 1) if frac == 1 else (k + 1, k)
        verts = [(edge * dA, zc - S / 2), (edge * dA, zc + S / 2), (apex * dA, zc)]
        c = np.array([az, zc])
        out = []
        for a, z in verts:
            a, z = c + shrink * (np.array([a, z]) - c)
            z = float(np.clip(z * k_z, 0.0, g.L))
            r = float(g.r_inner(z)) + sk.tile_thickness
            out.append([float(g.Xb(z)), r * math.cos(math.radians(a)), r * math.sin(math.radians(a))])
        tris.append(out)
    return np.array(tris)


def cyl_mesh(x0, x1, r, n=28, t0=0.0, t1=2 * np.pi):
    t, x = np.meshgrid(np.linspace(t0, t1, n), [x0, x1])
    return np.stack([x, r * np.cos(t), r * np.sin(t)], -1)


def draw_module(ax, T, poses, ls, cut=False, show_skin=True, alpha=1.0):
    g, mod = T.geo, T.mod
    sidx = {s.kind: j for j, s in enumerate(T.stations) if s.kind != "spacer"}
    for name, kind, z0, z1, r, _, mat in g.rigid_parts():
        j = sidx[kind]
        span = (-0.5 * np.pi, 0.5 * np.pi) if cut else (0.0, 2 * np.pi)   # cut: keep +y half
        P = cyl_mesh(float(g.X(z0)), float(g.X(z1)), r, t0=span[0], t1=span[1])
        W = to_world(T, poses, j, P.reshape(-1, 3)).reshape(P.shape)
        col = TPU if mat == "tpu" else PETG
        ax.plot_surface(W[..., 0], W[..., 1], W[..., 2], color=col, shade=True,
                        lightsource=ls, linewidth=0, alpha=alpha)
    if show_skin:
        tris = tile_triangles(T)
        keep = np.ones(len(tris), bool)
        if cut:
            keep = np.cos(np.radians(T.tiles.az)) > -0.05
        polys = [to_world(T, poses, int(T.tiles.station[n]), tris[n])
                 for n in np.where(keep)[0]]
        light = np.array([0.4, -0.5, 0.75])
        light /= np.linalg.norm(light)
        cols = []
        for P in polys:
            nrm = np.cross(P[1] - P[0], P[2] - P[0])
            nrm /= np.linalg.norm(nrm) + 1e-12
            v = 0.2 + 0.4 * abs(nrm @ light)
            cols.append((v, v, v * 1.04, 1.0))
        ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=FOLD,
                                             linewidths=0.25))


def draw_snake(ax, cfg, T, bends, R0, p0, ls):
    """Draw head, modules and tail. bends: (n, 3) pan, tilt, comp. Returns
    the centre-line points (world) for framing."""
    hl, hw, hh = cfg.head_size
    u, v = np.meshgrid(np.linspace(0, np.pi, 24), np.linspace(0, 2 * np.pi, 24))
    E = np.stack([0.4 * hl + hl * np.cos(u), hw * np.sin(u) * np.cos(v),
                  hh * np.sin(u) * np.sin(v)], -1) @ R0.T + p0
    ax.plot_surface(E[..., 0], E[..., 1], E[..., 2], color=PETG, shade=True, lightsource=ls,
                    linewidth=0)
    R, p, line = R0, p0, [p0 + R0 @ [1.4 * hl, 0, 0], p0]
    for i in range(len(bends)):
        poses = station_poses(T, R, p, *bends[i])
        draw_module(ax, T, poses, ls)
        line += [q for _, q in poses]
        Rl, pl = poses[-1]
        p = pl + Rl @ np.array([-cfg.module.pitch - T.frame_x[-1], 0, 0])
        R = Rl
        line.append(p)
    L = cfg.tail_length                                   # tapered tail cone
    t, x = np.meshgrid(np.linspace(0, 2 * np.pi, 24), np.linspace(0, 1, 6))
    r = cfg.module.socket_radius * (1 - 0.75 * x)
    P = np.stack([-L * x, r * np.cos(t), r * np.sin(t)], -1) @ R.T + p
    ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], color=PETG, shade=True, lightsource=ls,
                    linewidth=0)
    line.append(p + R @ [-L, 0, 0])
    return np.array(line)


def frame_axes(ax, pts, z_top=0.12, zoom=1.5, pad=0.06):
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(-0.01, z_top)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], z_top + 0.01), zoom=zoom)
    ax.set_axis_off()


def snake_render(cfg, path):
    T = _ModuleTemplate(cfg.module)
    g = preset("sidewinding", ramp_time=0)(1.0, cfg.n_modules)
    bends = np.stack([g["pan"], g["tilt"], g["comp"]], 1)
    fig = plt.figure(figsize=(14, 7), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)
    ls = LightSource(azdeg=315, altdeg=50)
    z0 = cfg.module.shoulder_radius + 0.003
    pts = draw_snake(ax, cfg, T, bends, Rz(0.35), np.array([0, 0, z0]), ls)
    frame_axes(ax, pts)
    ax.view_init(elev=30, azim=-125)
    plt.subplots_adjust(0, 0, 1, 1)
    plt.savefig(path, dpi=120, facecolor=BG)
    plt.close(fig)


def centre_line(cfg, T, bends, R0, p0):
    R, p, line = R0, p0, [p0]
    for b in bends:
        poses = station_poses(T, R, p, *b)
        line += [q for _, q in poses]
        Rl, pl = poses[-1]
        p = pl + Rl @ np.array([-cfg.module.pitch - T.frame_x[-1], 0, 0])
        R = Rl
        line.append(p)
    return np.array(line)


def large_snake(cfg, path, n_modules=16, waves=1.5, amp_deg=22.0):
    """A long snake in a lateral S, perspective plus a dimensioned top view."""
    T = _ModuleTemplate(cfg.module)
    i = np.arange(n_modules)
    ph = 2 * np.pi * waves * (i + 0.5) / n_modules
    bends = np.stack([np.radians(amp_deg) * np.cos(ph), np.zeros(n_modules),
                      np.zeros(n_modules)], 1)
    z0 = cfg.module.shoulder_radius + 0.003
    ls = LightSource(azdeg=300, altdeg=55)
    # turn the whole snake so it runs head (+x) to tail along the x axis
    c = centre_line(cfg, T, bends, np.eye(3), np.zeros(3))
    d = c[0] - c[-1]
    yaw = -math.atan2(d[1], d[0])
    # 3D view on its own square canvas (mplot3d axes are square), then cropped
    f3 = plt.figure(figsize=(16, 16), facecolor=BG)
    ax = f3.add_axes([0, 0, 1, 1], projection="3d", facecolor=BG)
    pts = draw_snake(ax, cfg, T, bends, Rz(yaw), np.array([0, 0, z0]), ls)
    ax.set_proj_type("ortho")
    frame_axes(ax, pts, z_top=0.1, zoom=1.0, pad=0.03)
    ax.view_init(elev=32, azim=-78)
    f3.canvas.draw()
    img = np.asarray(f3.canvas.buffer_rgba())[..., :3]
    plt.close(f3)
    bg = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)])
    mask = np.abs(img.astype(int) - bg).sum(-1) > 30
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    img = img[max(rows[0] - 20, 0):rows[-1] + 20, max(cols[0] - 20, 0):cols[-1] + 20]

    fig = plt.figure(figsize=(18, 10), facecolor=BG)
    ax = fig.add_axes([0.02, 0.3, 0.96, 0.58], facecolor=BG)
    ax.imshow(img)
    ax.axis("off")
    length = cfg.module.pitch * n_modules + cfg.tail_length + 1.4 * cfg.head_size[0]
    fig.text(0.02, 0.95, f"{n_modules} modules  ·  {length:.2f} m long  ·  "
             f"{360 * n_modules:,} taxels  ·  {4 * n_modules} motors  ·  "
             f"{2 * n_modules} cameras",
             color="w", fontsize=15, weight="bold")
    fig.text(0.02, 0.92, f"v0.5 module: pitch {1000 * cfg.module.pitch:.1f} mm, "
             f"OD {2000 * float(T.geo.r_outer(T.geo.L / 2)):.1f} mm, lateral S at "
             f"{amp_deg:.0f}° per module", color="#aab0b8", fontsize=11)
    # top view with a 1 m scale bar
    ax2 = fig.add_axes([0.06, 0.03, 0.88, 0.24], facecolor=BG)
    r = float(T.geo.r_outer(T.geo.L / 2))
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    c2 = pts[keep, :2]
    s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c2, axis=0), axis=1))])
    ss = np.linspace(0, s_[-1], 800)
    cx, cy = np.interp(ss, s_, c2[:, 0]), np.interp(ss, s_, c2[:, 1])
    tx, ty = np.gradient(cx), np.gradient(cy)
    nrm = np.hypot(tx, ty)
    nx, ny = -ty / nrm, tx / nrm
    hw = r * np.interp(ss, [0, 0.05, s_[-1] - cfg.tail_length, s_[-1]], [0.55, 1, 0.65, 0.15])
    ax2.fill(np.concatenate([cx + hw * nx, (cx - hw * nx)[::-1]]),
             np.concatenate([cy + hw * ny, (cy - hw * ny)[::-1]]), color="#4a4c52", zorder=2)
    ax2.plot(cx, cy, color=PETG, lw=0.8, zorder=3)
    for q in pts[2:-1:len(T.stations) + 1]:       # module joints (rear mating faces)
        ax2.plot(*q[:2], "o", color=PETG, ms=3, zorder=4)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min() - 0.12
    ax2.plot([x0, x0 + 1.0], [y0, y0], color="w", lw=3)
    ax2.text(x0 + 0.5, y0 - 0.06, "1 m", color="w", ha="center", va="top", fontsize=11)
    ax2.set_aspect("equal")
    ax2.set_xlim(pts[:, 0].min() - 0.1, pts[:, 0].max() + 0.1)
    ax2.set_ylim(y0 - 0.15, pts[:, 1].max() + 0.1)
    ax2.axis("off")
    ax2.set_title("top view", color="#aab0b8", fontsize=10, loc="left")
    plt.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


def camera_image(T, poses, cam, disp=None, size=240):
    pos, look, j = T.cams[cam]
    Rc, pc = poses[j]
    cam_w = to_world(T, poses, j, pos[None])[0]
    Rcam = Rc @ camera_rotation(look)
    tl = T.tiles
    mk = tl.marker.copy()
    if disp is not None:
        mk = mk + disp[:, None] * tl.normal
    W = np.array([to_world(T, poses, int(tl.station[n]), mk[n][None])[0] for n in range(tl.n)])
    p_cam = (W - cam_w) @ Rcam
    uv, vis, d = project_points(p_cam, size, size, "fisheye",
                                fisheye_fov_deg=T.mod.camera.fisheye_fov_deg)
    rest = np.linalg.norm(tl.marker - pos, axis=1)
    return splat_dots(uv[vis], (3.0 * rest / d)[vis], size, size)


def cutaway(cfg, path):
    T = _ModuleTemplate(cfg.module)
    I, o = np.eye(3), np.zeros(3)
    straight = station_poses(T, I, o, 0, 0, 0)
    bent = station_poses(T, I, o, 0.0, 0.35, 0.0)
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    ls = LightSource(azdeg=315, altdeg=50)
    ax = fig.add_subplot(2, 3, (1, 4), projection="3d", facecolor=BG)
    draw_module(ax, T, bent, ls, cut=True, alpha=0.95)
    # tendons, springs, spacers, cameras, markers
    sites = np.array([[to_world(T, bent, j, T.sites[j, k][None])[0] for k in range(4)]
                      for j in range(len(T.stations))])
    for k in range(4):
        ax.plot(*sites[:, k].T, color="#aab0b8", lw=5, alpha=0.45)     # spring columns
        ax.plot(*sites[:, k].T, color="#f5e663", lw=1.4)                # tendon
    for j, s in enumerate(T.stations):
        if s.kind == "spacer":
            q = np.linspace(0, 2 * np.pi, 60)
            x = float(T.geo.X(s.site_z))
            ring = np.stack([np.full_like(q, x), 0.0355 * np.cos(q), 0.0355 * np.sin(q)], 1)
            ax.plot(*to_world(T, bent, j, ring).T, color="#9fd8ff", lw=1.2)
    for name, (pos, look, j) in T.cams.items():
        w = to_world(T, bent, j, pos[None])[0]
        ax.scatter(*w, color="#22d3ee", s=60, marker="^", depthshade=False)
        ax.text(w[0], w[1], w[2] - 0.03, f"{name} cam", color="#22d3ee", fontsize=8, ha="center")
    sidx = {s.kind: j for j, s in enumerate(T.stations) if s.kind != "spacer"}
    for zc, az in T.geo.motor_boxes():
        a = math.radians(az)
        w = to_world(T, bent, sidx["pod"],
                     np.array([[float(T.geo.X(zc)), 0.026 * math.cos(a), 0.026 * math.sin(a)]]))[0]
        ax.scatter(*w, color="#c0c4cc", s=90, marker="s", depthshade=False)
    mk = np.array([to_world(T, bent, int(T.tiles.station[n]), T.tiles.marker[n][None])[0]
                   for n in range(T.tiles.n) if math.cos(math.radians(T.tiles.az[n])) > -0.05])
    ax.scatter(*mk.T, s=4, color="white", depthshade=False)
    ax.set_xlim(-0.19, 0.0)
    ax.set_ylim(-0.095, 0.095)
    ax.set_zlim(-0.06, 0.08)
    ax.set_box_aspect((0.19, 0.19, 0.14), zoom=1.45)
    ax.view_init(16, -70)
    ax.set_axis_off()
    ax.set_title("v0.5 module, tilted 20 deg (skin cut away: tendons yellow,\n"
                 "springs grey, spacer rings blue, motors in the pod)", color="w", fontsize=10)
    # tactile camera views
    press = np.zeros(T.tiles.n)
    top = T.tiles.normal[:, 2]
    d = np.linalg.norm(T.tiles.inner - T.tiles.inner[np.argmax(top * (np.abs(T.tiles.bz - 0.046) < 0.005))], axis=1)
    press -= 0.004 * np.exp(-(d / 0.015) ** 2)
    rest = camera_image(T, straight, "ring")
    pressed = camera_image(T, straight, "ring", press)
    overlay = np.stack([rest, pressed, pressed // 3], axis=-1)       # red = rest, green = pressed
    views = [("ring cam, straight", rest),
             ("ring cam, 4 mm press on top (red rest, green pressed)", overlay),
             ("pod cam, straight", camera_image(T, straight, "pod")),
             ("ring cam, tilted 20 deg", camera_image(T, bent, "ring"))]
    for k, (title, img) in enumerate(views):
        a = fig.add_subplot(2, 3, [2, 3, 5, 6][k])
        a.imshow(img, cmap="gray")
        a.set_title(title, color="w", fontsize=10)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs")
    ap.add_argument("--modules", type=int, default=5)
    ap.add_argument("--large", type=int, default=16, help="modules in the long-snake render")
    ap.add_argument("--only", choices=["snake", "cutaway", "large"], default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = SnakeConfig(n_modules=a.modules)
    if a.only in (None, "snake"):
        snake_render(cfg, os.path.join(a.out, "snake_render.png"))
    if a.only in (None, "cutaway"):
        cutaway(cfg, os.path.join(a.out, "module_cutaway_tactile.png"))
    if a.only in (None, "large"):
        large_snake(cfg, os.path.join(a.out, "large_snake.png"), n_modules=a.large)
    print(f"wrote renders to {a.out}/")


if __name__ == "__main__":
    main()
