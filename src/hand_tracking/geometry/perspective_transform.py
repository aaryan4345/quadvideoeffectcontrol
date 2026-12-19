"""Perspective transformation of a quadrilateral to an upright rectangle.

The four vertices are mapped, in order, to the output corners top-left,
top-right, bottom-right, bottom-left. With ``build_quadrilateral``'s ordering
(clockwise on screen from the corner nearest the top-left) this keeps the
content upright for normal hand poses.

Coordinates follow ``core.coordinates``: continuous pixel coordinates where
pixel ``(i, j)`` covers ``[i, i+1) x [j, j+1)``. The returned matrix maps frame
coordinates to output coordinates in that convention. OpenCV treats integer
coordinates as pixel centres, so the matrix is converted before warping; this
makes an axis-aligned rectangle warp to an exact copy of its pixels.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_TO_CONTINUOUS = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])  # OpenCV -> continuous
_TO_OPENCV = np.linalg.inv(_TO_CONTINUOUS)


def default_output_size(vertices: np.ndarray, max_side: int = 2048) -> tuple[int, int]:
    """``(width, height)`` from the average lengths of opposite edges, capped at ``max_side``."""
    v = np.asarray(vertices, dtype=np.float64)
    width = (np.linalg.norm(v[1] - v[0]) + np.linalg.norm(v[2] - v[3])) / 2
    height = (np.linalg.norm(v[3] - v[0]) + np.linalg.norm(v[2] - v[1])) / 2
    scale = min(1.0, max_side / max(width, height, 1e-9))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def perspective_matrix(vertices: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    """3 x 3 matrix mapping the 4 vertices to the corners of a ``(width, height)`` rectangle."""
    v = np.asarray(vertices, dtype=np.float32)
    if v.shape != (4, 2):
        raise ValueError(f"vertices must have shape (4, 2), got {v.shape}")
    w, h = output_size
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    return cv2.getPerspectiveTransform(v, dst).astype(np.float64)


def warp_to_rectangle(
    frame: np.ndarray,
    vertices: np.ndarray,
    output_size: tuple[int, int] | None = None,
    *,
    max_side: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Map the quadrilateral's content onto an upright rectangle.

    Args:
        frame: image (any number of channels); never modified.
        vertices: ``(4, 2)`` ordered vertices in pixels.
        output_size: ``(width, height)``; default from edge lengths.
        max_side: cap for the default size.

    Returns:
        ``(warped image, matrix)`` where ``matrix`` maps frame coordinates to
        warped-image coordinates. Areas of the quadrilateral outside the frame
        come out black.
    """
    if output_size is None:
        output_size = default_output_size(vertices, max_side)
    matrix = perspective_matrix(vertices, output_size)
    cv_matrix = _TO_OPENCV @ matrix @ _TO_CONTINUOUS
    warped = cv2.warpPerspective(
        frame, cv_matrix, (int(output_size[0]), int(output_size[1])),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return warped, matrix


def map_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3 x 3 perspective matrix to ``(n, 2)`` points."""
    p = np.asarray(points, dtype=np.float64)
    homogeneous = np.hstack([p, np.ones((len(p), 1))]) @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]
