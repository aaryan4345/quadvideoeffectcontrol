"""Coordinate conventions and conversions.

All coordinates refer to the *processed frame*: the exact image array passed to
the engine, of size ``(width, height)``.

Normalized coordinates
    Origin at the top-left corner of the image, x to the right, y downwards.
    ``x = 0`` is the left edge and ``x = 1`` the right edge; likewise for y.
    Values can be slightly outside 0..1 when the model places a point beyond
    the image edge. They are kept as-is (never clamped) and flagged with
    ``in_frame = False``.

Pixel coordinates
    Same origin and axes, measured in pixels as floats:
    ``x_px = x_norm * width`` and ``y_px = y_norm * height``.
    Pixel ``(i, j)`` of the image covers ``[i, i+1) x [j, j+1)``. Round only
    when drawing or indexing (see ``to_int_point``).

Mirroring
    A horizontal flip maps ``x_norm -> 1 - x_norm`` and ``x_px -> width - x_px``.
    y is unchanged.

z (relative depth)
    Provided by MediaPipe with the wrist as origin; smaller (more negative)
    means closer to the camera. Roughly the same scale as normalized x.
    It is not in metres and is unreliable as absolute depth.
"""

from __future__ import annotations

import math

Point = tuple[float, float]
FrameSize = tuple[int, int]  # (width, height)


def normalized_to_pixel(point: Point, frame_size: FrameSize) -> Point:
    """Convert a normalized ``(x, y)`` to pixel ``(x, y)``."""
    width, height = frame_size
    return (point[0] * width, point[1] * height)


def pixel_to_normalized(point: Point, frame_size: FrameSize) -> Point:
    """Convert a pixel ``(x, y)`` to normalized ``(x, y)``."""
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError(f"frame size must be positive, got {frame_size}")
    return (point[0] / width, point[1] / height)


def mirror_normalized(point: Point) -> Point:
    """Horizontally mirror a normalized point."""
    return (1.0 - point[0], point[1])


def mirror_pixel(point: Point, frame_size: FrameSize) -> Point:
    """Horizontally mirror a pixel point in a frame of ``frame_size``."""
    return (frame_size[0] - point[0], point[1])


def is_in_frame(normalized: Point) -> bool:
    """True if a normalized point lies inside the image (edges included)."""
    return 0.0 <= normalized[0] <= 1.0 and 0.0 <= normalized[1] <= 1.0


def to_int_point(point: Point) -> tuple[int, int]:
    """Pixel point to the integer pixel that contains it (for drawing/indexing)."""
    return (math.floor(point[0]), math.floor(point[1]))
