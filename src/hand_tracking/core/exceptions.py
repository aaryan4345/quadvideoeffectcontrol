"""Error types raised by the hand tracking engine.

Problems that are normal during tracking (a hand leaves the frame, an invalid
quadrilateral) are never raised as exceptions; they are reported in the
frame result instead. Exceptions are for programming errors and for failures
the caller has to act on (missing model, camera unplugged).
"""

from __future__ import annotations


class HandTrackingError(Exception):
    """Base class for every error raised by this package."""


class ConfigurationError(HandTrackingError, ValueError):
    """A configuration value is invalid."""


class ModelNotFoundError(HandTrackingError, FileNotFoundError):
    """The hand landmark model file could not be found."""


class InvalidFrameError(HandTrackingError, ValueError):
    """A frame passed to the engine is empty or has the wrong shape or dtype."""


class EngineNotStartedError(HandTrackingError, RuntimeError):
    """The engine was used before ``start()`` was called."""


class CameraError(HandTrackingError, RuntimeError):
    """Base class for camera problems."""


class CameraOpenError(CameraError):
    """The camera could not be opened or did not deliver a first frame."""


class CameraDisconnectedError(CameraError):
    """An open camera stopped delivering frames."""
