"""Video helpers: record a policy episode from an env and write it to disk.

    from softsnake.video import record_episode, write_video
    frames, stats = record_episode(env, policy, max_seconds=20, label="step 1M")
    write_video(frames, "run/videos/step_1000000.mp4", fps=25)

Output format follows the file extension. MP4 uses imageio + imageio-ffmpeg,
or falls back to OpenCV; GIF uses Pillow. If MP4 can't be written,
``write_video`` writes a GIF next to it and returns that path.

On a headless machine, MuJoCo needs an offscreen GL backend:
``MUJOCO_GL=egl`` (NVIDIA / most Linux) or ``MUJOCO_GL=osmesa``.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------
def write_video(frames: Sequence[np.ndarray], path: str, fps: float = 25.0) -> str:
    """Write RGB uint8 frames (H, W, 3). Returns the path actually written."""
    if not len(frames):
        raise ValueError("no frames to write")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    frames = [_even(np.ascontiguousarray(f, dtype=np.uint8)) for f in frames]
    ext = os.path.splitext(path)[1].lower()
    if ext == ".gif":
        return _write_gif(frames, path, fps)
    for writer in (_write_imageio, _write_cv2):
        try:
            writer(frames, path, fps)
            if os.path.exists(path) and os.path.getsize(path) > 0:
                return path
        except Exception:
            pass
    return _write_gif(frames, os.path.splitext(path)[0] + ".gif", fps)


def _even(f):
    """H.264 wants even dimensions."""
    h, w = f.shape[:2]
    return f[: h - h % 2, : w - w % 2]


def _write_imageio(frames, path, fps):
    import imageio.v2 as iio
    with iio.get_writer(path, fps=fps, codec="libx264", quality=7,
                        macro_block_size=1, pixelformat="yuv420p") as w:
        for f in frames:
            w.append_data(f)


def _write_cv2(frames, path, fps):
    import cv2
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("cv2 VideoWriter failed")
    for f in frames:
        vw.write(f[..., ::-1])
    vw.release()


def _write_gif(frames, path, fps):
    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(round(1000 / fps)), loop=0)
    return path


# --------------------------------------------------------------------------
# decoration
# --------------------------------------------------------------------------
def annotate(frame: np.ndarray, lines: Sequence[str], colour=(255, 255, 255)) -> np.ndarray:
    """Draw text lines in the top-left corner on a dark band."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame
    img = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    h = 14 * len(lines) + 8
    w = max([8 * len(s) for s in lines] + [1]) + 12
    d.rectangle([0, 0, min(w, img.width), h], fill=(0, 0, 0, 140))
    for k, s in enumerate(lines):
        d.text((6, 4 + 14 * k), s, fill=colour)
    return np.asarray(img)


def tactile_strip(frame: np.ndarray, images: Sequence[np.ndarray], size: int = 96,
                  labels: Optional[Sequence[str]] = None) -> np.ndarray:
    """Paste grayscale tactile images (one per module) along the bottom-right."""
    if not len(images):
        return frame
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame
    out = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
    W, H = out.size
    n_fit = max(1, (W - 4) // (size + 4))
    for k, im in enumerate(list(images)[:n_fit]):
        tile = Image.fromarray(np.ascontiguousarray(im, dtype=np.uint8)).convert("RGB")
        tile = tile.resize((size, size))
        x = W - (k + 1) * (size + 4)
        y = H - size - 4
        out.paste(tile, (x, y))
        if labels:
            ImageDraw.Draw(out).text((x + 3, y + 2), labels[k], fill=(255, 220, 80))
    return np.asarray(out)


# --------------------------------------------------------------------------
# recording
# --------------------------------------------------------------------------
def record_episode(env, policy: Callable[[np.ndarray], np.ndarray],
                   max_seconds: float = 30.0, fps: float = 25.0,
                   label: str = "", tactile: bool = True, camera: str = "ring",
                   reset_kwargs: Optional[dict] = None
                   ) -> Tuple[List[np.ndarray], Dict]:
    """Run one episode with ``policy(obs) -> action`` and return the frames
    and a summary. ``env`` must have ``render_mode="rgb_array"``.

    Frames are taken every ``1 / fps`` seconds of sim time (playback is real
    time at that fps). With ``tactile=True`` each frame also shows the
    sensorised modules' synthetic marker images from ``camera``.
    """
    obs, info = env.reset(**(reset_kwargs or {}))
    dt = getattr(env, "dt", 0.02)
    every = max(1, int(round(1.0 / (fps * dt))))
    frames, ret, steps = [], 0.0, 0
    info = dict(info)
    term = trunc = False
    max_steps = int(round(max_seconds / dt))

    def snap():
        f = env.render()
        if f is None:
            raise RuntimeError("env.render() returned None: create the env with "
                               "render_mode='rgb_array'")
        lines = [s for s in (label, _status(info, steps * dt)) if s]
        f = annotate(f, lines)
        sim = getattr(env, "sim", None)
        if tactile and sim is not None and getattr(sim, "tactile", None):
            ims = [t.marker_image(sim.data, camera=camera) for t in sim.tactile.values()]
            f = tactile_strip(f, ims, labels=[f"m{i}" for i in sim.tactile])
        frames.append(f)

    snap()
    while steps < max_steps and not (term or trunc):
        obs, r, term, trunc, step_info = env.step(policy(obs))
        info.update(step_info)
        ret += float(r)
        steps += 1
        if steps % every == 0 or term or trunc:
            snap()
    ending = ("success" if info.get("success") else "off route" if info.get("off_route")
              else "stalled" if info.get("stalled") else "truncated" if trunc
              else "time limit")
    if frames:   # hold the last frame for a second with the outcome
        last = annotate(frames[-1], [label, _status(info, steps * dt), ending.upper()])
        frames += [last] * int(fps)
    stats = dict(ret=ret, steps=steps, seconds=steps * dt, ending=ending,
                 success=bool(info.get("success", False)),
                 progress=float(info.get("progress", 0.0)),
                 route_length=float(info.get("route_length", 0.0)),
                 difficulty=info.get("difficulty"))
    return frames, stats


def _status(info, t):
    parts = [f"t {t:5.1f} s"]
    if "progress" in info and "route_length" in info:
        parts.append(f"progress {info['progress']:.2f}/{info['route_length']:.2f} m")
    if "segment" in info:
        parts.append(str(info["segment"]))
    if info.get("difficulty") is not None:
        parts.append(f"difficulty {info['difficulty']:.2f}")
    return "  ".join(parts)
