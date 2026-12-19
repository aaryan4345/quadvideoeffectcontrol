"""Extract the pixels inside a quadrilateral, and assemble ``Selection`` results.

All outputs are new arrays; the input frame is never modified.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from hand_tracking.core.configuration import SelectionConfig
from hand_tracking.core.frames import validate_frame
from hand_tracking.core.models import Quadrilateral, Selection, readonly
from hand_tracking.geometry.perspective_transform import warp_to_rectangle
from hand_tracking.selection.selection_mask import create_mask, polygon_mask_region


def clipped_bounding_rect(vertices: np.ndarray, frame_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """``(x, y, w, h)`` of the pixels the polygon can cover, clipped to the frame."""
    width, height = frame_size
    v = np.asarray(vertices, dtype=np.float64)
    x0 = min(max(math.floor(v[:, 0].min()), 0), width)
    y0 = min(max(math.floor(v[:, 1].min()), 0), height)
    x1 = min(max(math.ceil(v[:, 0].max()), 0), width)
    y1 = min(max(math.ceil(v[:, 1].max()), 0), height)
    return (x0, y0, x1 - x0, y1 - y0)


def extract_region(
    frame: np.ndarray, vertices: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Cut out the quadrilateral as a BGRA image of its bounding rectangle.

    Returns ``(region_bgra, (x, y, w, h))``. ``region_bgra[r, c]`` corresponds to
    ``frame[y + r, x + c]``; alpha is 255 inside the quadrilateral and 0
    outside, where the colour is also set to black. The region may be empty
    (``w`` or ``h`` = 0) if the quadrilateral lies entirely outside the frame.

    ``mask``: optional full-frame mask from ``create_mask`` for the same
    vertices; passing it avoids computing the mask a second time.
    """
    validate_frame(frame)
    height, width = frame.shape[:2]
    x, y, w, h = clipped_bounding_rect(vertices, (width, height))
    if w == 0 or h == 0:
        return np.zeros((h, w, 4), dtype=np.uint8), (x, y, w, h)
    if mask is not None:
        if mask.shape != (height, width):
            raise ValueError(f"mask shape {mask.shape} does not match the frame {(height, width)}")
        local_mask = np.ascontiguousarray(mask[y:y + h, x:x + w])
    else:
        local_mask = polygon_mask_region(vertices, (x, y, w, h))
    crop = frame[y:y + h, x:x + w]
    colour = cv2.bitwise_and(crop, crop, mask=local_mask)  # new buffer; black where mask is 0
    region = cv2.merge([*cv2.split(colour), local_mask])   # new BGRA buffer
    return region, (x, y, w, h)


def make_selection(frame: np.ndarray, quadrilateral: Quadrilateral, config: SelectionConfig) -> Selection | None:
    """Build the requested outputs for a valid quadrilateral, or ``None``.

    Returns ``None`` when the quadrilateral is invalid or no output is enabled.
    """
    if not quadrilateral.valid or quadrilateral.vertices is None or not config.any_enabled:
        return None
    validate_frame(frame)
    height, width = frame.shape[:2]
    vertices = quadrilateral.vertices
    rect = clipped_bounding_rect(vertices, (width, height))
    mask = readonly(create_mask((width, height), vertices)) if config.mask else None
    region = None
    if config.extract_region:
        region, rect = extract_region(frame, vertices, mask)
        readonly(region)
    warped = matrix = None
    if config.perspective:
        warped, matrix = warp_to_rectangle(frame, vertices, config.perspective_size,
                                           max_side=config.perspective_max_side)
        readonly(warped)
        readonly(matrix)
    return Selection(bounding_rect=rect, mask=mask, region_bgra=region, warped=warped, warp_matrix=matrix)
