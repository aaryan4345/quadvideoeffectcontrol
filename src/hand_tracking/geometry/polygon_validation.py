"""Polygon measurements and checks used to validate quadrilaterals.

Pure NumPy; every function takes an ``(n, 2)`` array of points in pixels.
Image coordinates have y pointing down, so a positive ``signed_area`` here
means the vertices run clockwise *on screen*.
"""

from __future__ import annotations

import itertools

import numpy as np


def signed_area(polygon: np.ndarray) -> float:
    """Shoelace area; positive when the vertices run clockwise on screen (y down)."""
    x, y = polygon[:, 0], polygon[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
    return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])


def segments_intersect(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> bool:
    """True if segment p1-p2 and segment q1-q2 touch or cross."""
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return (
        (d1 == 0 and _on_segment(q1, p1, q2))
        or (d2 == 0 and _on_segment(q1, p2, q2))
        or (d3 == 0 and _on_segment(p1, q1, p2))
        or (d4 == 0 and _on_segment(p1, q2, p2))
    )


def is_self_intersecting(polygon: np.ndarray) -> bool:
    """True if any two non-adjacent edges of the closed polygon touch or cross."""
    n = len(polygon)
    edges = [(polygon[i], polygon[(i + 1) % n]) for i in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        if j == i + 1 or (i == 0 and j == n - 1):
            continue  # adjacent edges share a vertex
        if segments_intersect(*edges[i], *edges[j]):
            return True
    return False


def is_convex(polygon: np.ndarray) -> bool:
    """True if every turn has the same direction (no dent) and the polygon is not degenerate."""
    n = len(polygon)
    signs = [np.sign(_cross(polygon[i], polygon[(i + 1) % n], polygon[(i + 2) % n])) for i in range(n)]
    nonzero = [s for s in signs if s != 0]
    return len(nonzero) == n and (all(s > 0 for s in nonzero) or all(s < 0 for s in nonzero))


def min_pairwise_distance(points: np.ndarray) -> float:
    return float(min(np.linalg.norm(a - b) for a, b in itertools.combinations(points, 2)))


def min_triangle_height(points: np.ndarray) -> float:
    """Smallest distance from any point to the line through two others.

    Near zero means three of the points are (almost) on one line.
    """
    best = np.inf
    for a, b, c in itertools.combinations(points, 3):
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):  # distance of r from line p-q
            base = np.linalg.norm(q - p)
            if base > 0:
                best = min(best, abs(_cross(p, q, r)) / base)
    return float(best) if np.isfinite(best) else 0.0


def all_in_bounds(points: np.ndarray, frame_size: tuple[int, int]) -> bool:
    """True if every point lies inside ``[0, width] x [0, height]``."""
    width, height = frame_size
    return bool(np.all((points[:, 0] >= 0) & (points[:, 0] <= width) & (points[:, 1] >= 0) & (points[:, 1] <= height)))
