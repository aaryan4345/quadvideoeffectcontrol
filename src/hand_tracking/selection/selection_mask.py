"""Binary selection masks for polygons.

Rule: pixel ``(i, j)`` (covering ``[i, i+1) x [j, j+1)``, see ``core.coordinates``)
is inside when its centre ``(i + 0.5, j + 0.5)`` is inside the polygon, using
the even-odd rule with half-open edges. Every pixel therefore belongs to
exactly one side of a shared edge, and a 200 x 200 px square covers exactly
40,000 pixels. (OpenCV's ``fillPoly`` also fills every pixel the outline
touches, which over-counts by about one pixel along the edges — measured in
Phase 10 — so it is not used here.)

Implemented as a vectorised scanline fill: per pixel row, the polygon edges are
intersected with the row's centre line and the spans between pairs of
crossings are filled. Pure NumPy.
"""

from __future__ import annotations

import math

import numpy as np


def _fill(height: int, width: int, vertices: np.ndarray, row0: int, row1: int) -> np.ndarray:
    """Mask rows ``row0..row1-1`` of a ``height x width`` image (returns ``(row1-row0, width)``)."""
    rows = row1 - row0
    out = np.zeros((rows, width), dtype=np.uint8)
    if rows <= 0 or width <= 0:
        return out
    cy = np.arange(row0, row1, dtype=np.float64) + 0.5          # (rows,)
    a = vertices
    b = np.roll(vertices, -1, axis=0)
    ay, by = a[:, 1][None, :], b[:, 1][None, :]                # (1, n)
    ax, bx = a[:, 0][None, :], b[:, 0][None, :]
    c = cy[:, None]                                            # (rows, 1)
    crosses = ((ay <= c) & (c < by)) | ((by <= c) & (c < ay))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = ax + (c - ay) * (bx - ax) / (by - ay)
    x = np.where(crosses, x, np.inf)
    x.sort(axis=1)
    count = crosses.sum(axis=1)
    # only the columns the polygon can cover (pixel i is covered only if x_min <= i + 0.5 < x_max)
    col0 = int(min(max(math.floor(vertices[:, 0].min()), 0), width))
    col1 = int(min(max(math.ceil(vertices[:, 0].max()), 0), width))
    if col1 <= col0:
        return out
    cols = np.arange(col0, col1, dtype=np.int64)[None, :]
    inside = np.zeros((rows, col1 - col0), dtype=bool)
    for k in range(0, x.shape[1] - 1, 2):
        if not (count >= k + 2).any():
            break
        # columns i with x_start <= i + 0.5 < x_end (rows without this pair get start=end=width)
        start = np.ceil(np.clip(x[:, k], -1, width + 1) - 0.5)
        end = np.ceil(np.clip(x[:, k + 1], -1, width + 1) - 0.5)
        start = np.where(count >= k + 2, start, width)[:, None]
        end = np.where(count >= k + 2, end, width)[:, None]
        inside |= (cols >= start) & (cols < end)
    out[:, col0:col1][inside] = 255
    return out


def polygon_mask_region(vertices: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    """Mask for just the rectangle ``(x, y, w, h)``: shape ``(h, w)``, values 0 or 255."""
    x, y, w, h = rect
    local = np.asarray(vertices, dtype=np.float64) - np.array([x, y], dtype=np.float64)
    return _fill(h, w, local, 0, h)


def create_mask(frame_size: tuple[int, int], vertices: np.ndarray) -> np.ndarray:
    """Full-frame selection mask.

    Args:
        frame_size: ``(width, height)``.
        vertices: ``(n, 2)`` polygon in pixel coordinates (any order that does
            not cross itself; parts outside the frame are simply clipped).

    Returns:
        ``(height, width)`` ``uint8`` array, 255 inside and 0 outside, aligned
        with the frame so ``mask[y, x]`` refers to ``frame[y, x]``.
    """
    width, height = frame_size
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
        raise ValueError(f"vertices must have shape (n >= 3, 2), got {v.shape}")
    mask = np.zeros((height, width), dtype=np.uint8)
    row0 = max(0, math.floor(v[:, 1].min()))
    row1 = min(height, math.ceil(v[:, 1].max()) + 1)
    if row1 > row0:
        mask[row0:row1] = _fill(height, width, v, row0, row1)
    return mask
