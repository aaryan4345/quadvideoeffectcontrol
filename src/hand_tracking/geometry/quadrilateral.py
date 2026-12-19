"""Quadrilateral construction from any four points.

Independent of hand tracking: ``build_quadrilateral`` accepts four ``(x, y)``
pixel points from any source (fingertips, a mouse, another tracker). Missing
points may be given as ``None`` (or NaN).

Vertex ordering
    Four points can be joined in only three different cycles. Among them the
    one that does not cross itself and has the largest area is chosen (for a
    convex set exactly one cycle does not cross itself). The result is then
    turned clockwise on screen and rotated to start at the corner nearest the
    top-left of the image. So the outline never depends on detection order and
    crossed hands still give a correct boundary.

Validation
    See ``QuadIssue``. All issues found are reported; ``valid`` ignores only the
    issues the config explicitly allows (non-convex, out-of-bounds).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from hand_tracking.core.configuration import QuadrilateralConfig
from hand_tracking.core.models import QuadIssue, Quadrilateral, readonly
from hand_tracking.geometry.polygon_validation import (
    all_in_bounds,
    is_convex,
    is_self_intersecting,
    min_pairwise_distance,
    min_triangle_height,
    signed_area,
)

PointLike = Sequence[float] | None

# The three distinct cycles through 4 points (up to rotation and direction).
_CYCLES = ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3))


def _as_points(points: Sequence[PointLike] | np.ndarray) -> np.ndarray | None:
    """Convert input to a (4, 2) float array, or None if any point is missing."""
    if isinstance(points, np.ndarray):
        array = points.astype(np.float64)
    else:
        if len(points) != 4:
            raise ValueError(f"expected 4 points, got {len(points)}")
        if any(p is None for p in points):
            return None
        array = np.array([[float(p[0]), float(p[1])] for p in points], dtype=np.float64)
    if array.shape != (4, 2):
        raise ValueError(f"expected 4 points of (x, y), got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        return None
    return array


def order_vertices(points: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Order 4 points around the boundary.

    Returns the ordered ``(4, 2)`` array (clockwise on screen, starting nearest
    the top-left) and, for each output vertex, the index of its input point.
    """
    best: tuple[int, ...] | None = None
    best_key = None
    for cycle in _CYCLES:
        polygon = points[list(cycle)]
        key = (not is_self_intersecting(polygon), abs(signed_area(polygon)))
        if best_key is None or key > best_key:
            best, best_key = cycle, key
    order = list(best)  # type: ignore[arg-type]
    if signed_area(points[order]) < 0:
        order = [order[0]] + order[:0:-1]  # reverse direction, keep first
    start = min(range(4), key=lambda k: (points[order[k]].sum(), points[order[k]][0]))
    order = order[start:] + order[:start]
    return points[order].copy(), tuple(order)


def _bounding_rect(vertices: np.ndarray, frame_size: tuple[int, int] | None) -> tuple[int, int, int, int]:
    x0, y0 = math.floor(vertices[:, 0].min()), math.floor(vertices[:, 1].min())
    x1, y1 = math.ceil(vertices[:, 0].max()), math.ceil(vertices[:, 1].max())
    if frame_size is not None:
        width, height = frame_size
        x0, x1 = min(max(x0, 0), width), min(max(x1, 0), width)
        y0, y1 = min(max(y0, 0), height), min(max(y1, 0), height)
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def build_quadrilateral(
    points: Sequence[PointLike] | np.ndarray,
    frame_size: tuple[int, int] | None = None,
    config: QuadrilateralConfig | None = None,
) -> Quadrilateral:
    """Order and validate four points.

    Args:
        points: four ``(x, y)`` pixel points (``None`` or NaN = missing), in any order.
        frame_size: ``(width, height)``; enables the out-of-bounds check,
            the area-fraction check and clipping of ``bounding_rect``.
        config: thresholds; defaults to ``QuadrilateralConfig()``.
    """
    cfg = config or QuadrilateralConfig()
    array = _as_points(points)
    if array is None:
        return Quadrilateral(None, (), False, (QuadIssue.MISSING_POINTS,), 0.0, False, False, None)

    vertices, source_order = order_vertices(array)
    issues: list[QuadIssue] = []
    if min_pairwise_distance(array) < cfg.min_vertex_distance_px:
        issues.append(QuadIssue.DUPLICATE_POINTS)
    elif min_triangle_height(array) < cfg.collinear_tolerance_px:
        issues.append(QuadIssue.COLLINEAR)
    if is_self_intersecting(vertices):
        issues.append(QuadIssue.SELF_INTERSECTING)
    convex = is_convex(vertices)
    degenerate = QuadIssue.DUPLICATE_POINTS in issues or QuadIssue.COLLINEAR in issues
    if not convex and not degenerate:
        issues.append(QuadIssue.NON_CONVEX)
    area = abs(signed_area(vertices))
    min_area = cfg.min_area_px
    if frame_size is not None:
        min_area = max(min_area, cfg.min_area_fraction * frame_size[0] * frame_size[1])
    if area < min_area:
        issues.append(QuadIssue.TOO_SMALL)
    if frame_size is not None and not all_in_bounds(vertices, frame_size):
        issues.append(QuadIssue.OUT_OF_BOUNDS)

    allowed = set()
    if cfg.allow_non_convex:
        allowed.add(QuadIssue.NON_CONVEX)
    if cfg.allow_out_of_bounds:
        allowed.add(QuadIssue.OUT_OF_BOUNDS)
    valid = all(issue in allowed for issue in issues)

    return Quadrilateral(
        vertices=readonly(vertices),
        source_order=source_order,
        valid=valid,
        issues=tuple(issues),
        area=float(area),
        is_convex=convex,
        input_crossed=is_self_intersecting(array),
        bounding_rect=_bounding_rect(vertices, frame_size),
    )
