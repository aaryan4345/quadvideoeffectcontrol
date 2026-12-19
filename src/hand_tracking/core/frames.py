"""Frame validation shared by detection and selection (no MediaPipe import)."""

from __future__ import annotations

import numpy as np

from hand_tracking.core.exceptions import InvalidFrameError


def validate_frame(frame: object) -> np.ndarray:
    """Check that ``frame`` is a non-empty ``uint8`` array of shape ``(H, W, 3)``."""
    if not isinstance(frame, np.ndarray):
        raise InvalidFrameError(f"frame must be a numpy array, got {type(frame).__name__}")
    if frame.dtype != np.uint8:
        raise InvalidFrameError(f"frame dtype must be uint8, got {frame.dtype}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise InvalidFrameError(f"frame shape must be (height, width, 3), got {frame.shape}")
    if frame.shape[0] == 0 or frame.shape[1] == 0:
        raise InvalidFrameError(f"frame is empty, shape {frame.shape}")
    return frame
