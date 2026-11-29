"""Small dependency-free helpers (PNG writing, image tiling)."""
from __future__ import annotations

import struct
import zlib
from typing import Sequence

import numpy as np


def save_png(path: str, img: np.ndarray):
    """Write a uint8 grayscale (H, W) or RGB (H, W, 3) image as PNG."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    if img.ndim == 2:
        color = 0
    elif img.ndim == 3 and img.shape[2] == 3:
        color = 2
    else:
        raise ValueError("expected (H, W) or (H, W, 3)")
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def tile(images: Sequence[np.ndarray], cols: int, pad: int = 2) -> np.ndarray:
    """Tile equally sized images into a grid."""
    images = list(images)
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    shape = (rows * (h + pad) - pad, cols * (w + pad) - pad) + images[0].shape[2:]
    out = np.full(shape, 40, dtype=np.uint8)
    for n, im in enumerate(images):
        r, c = divmod(n, cols)
        out[r * (h + pad):r * (h + pad) + h, c * (w + pad):c * (w + pad) + w] = im
    return out
