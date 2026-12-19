"""Hand tracking engine — public API.

Only names listed in ``__all__`` are part of the public API. More are added as each
development phase is completed (see PROJECT_STATE.md).
"""

from hand_tracking.camera import CameraFrame, CameraInfo, CameraManager, list_cameras
from hand_tracking.core.configuration import (
    CameraConfig,
    DetectionConfig,
    EngineConfig,
    QuadrilateralConfig,
    SelectionConfig,
    SmoothingConfig,
)
from hand_tracking.core.coordinates import (
    is_in_frame,
    mirror_normalized,
    mirror_pixel,
    normalized_to_pixel,
    pixel_to_normalized,
)
from hand_tracking.core.models import (
    Finger,
    Fingertip,
    FrameResult,
    FingertipId,
    Hand,
    HandSide,
    Landmark,
    LandmarkName,
    PointStatus,
    QuadIssue,
    Quadrilateral,
    Selection,
    Timings,
    TrackingState,
    TrackingStatus,
)
from hand_tracking.detection.fingertip_extractor import extract_fingertips
from hand_tracking.detection.landmark_processor import HandAssignment, LandmarkProcessor
from hand_tracking.detection.fingertip_extractor import select_points
from hand_tracking.geometry import build_quadrilateral, map_points, order_vertices, perspective_matrix, warp_to_rectangle
from hand_tracking.selection import create_mask, extract_region, make_selection
from hand_tracking.visualization import RenderConfig, Renderer, apply_effect, effect_label, effect_names
from hand_tracking.tracking import HandTracker, TrackerOutput, evaluate_status
from hand_tracking.core.engine import HandTrackingEngine
from hand_tracking.core.exceptions import (
    CameraDisconnectedError,
    CameraError,
    CameraOpenError,
    ConfigurationError,
    EngineNotStartedError,
    HandTrackingError,
    InvalidFrameError,
    ModelNotFoundError,
)

__version__ = "0.1.0"

# Detection names are loaded on first use, so importing the package (for example
# to use only geometry) does not pay MediaPipe's import time (~0.4 s measured).
_LAZY = {
    "HandDetector": "hand_tracking.detection.hand_detector",
    "MediaPipeHandDetector": "hand_tracking.detection.hand_detector",
    "RawDetection": "hand_tracking.detection.hand_detector",
    "resolve_model_path": "hand_tracking.detection.hand_detector",
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'hand_tracking' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))

__all__ = [
    "apply_effect",
    "effect_label",
    "effect_names",
    "RenderConfig",
    "Renderer",
    "Timings",
    "FrameResult",
    "EngineConfig",
    "HandTrackingEngine",
    "make_selection",
    "extract_region",
    "create_mask",
    "warp_to_rectangle",
    "perspective_matrix",
    "map_points",
    "Selection",
    "SelectionConfig",
    "select_points",
    "order_vertices",
    "build_quadrilateral",
    "Quadrilateral",
    "QuadIssue",
    "QuadrilateralConfig",
    "evaluate_status",
    "TrackerOutput",
    "HandTracker",
    "TrackingStatus",
    "TrackingState",
    "SmoothingConfig",
    "pixel_to_normalized",
    "normalized_to_pixel",
    "mirror_pixel",
    "mirror_normalized",
    "is_in_frame",
    "extract_fingertips",
    "PointStatus",
    "LandmarkProcessor",
    "LandmarkName",
    "Landmark",
    "HandSide",
    "HandAssignment",
    "Hand",
    "FingertipId",
    "Fingertip",
    "Finger",
    "CameraConfig",
    "CameraDisconnectedError",
    "CameraError",
    "CameraFrame",
    "CameraInfo",
    "CameraManager",
    "CameraOpenError",
    "ConfigurationError",
    "DetectionConfig",
    "EngineNotStartedError",
    "HandDetector",
    "HandTrackingError",
    "InvalidFrameError",
    "MediaPipeHandDetector",
    "ModelNotFoundError",
    "RawDetection",
    "list_cameras",
    "resolve_model_path",
]
