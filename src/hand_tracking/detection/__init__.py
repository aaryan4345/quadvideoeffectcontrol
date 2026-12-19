"""Hand detection, landmark processing and fingertip extraction.

``hand_detector`` (which imports MediaPipe) is loaded lazily, so the pure-Python
parts of this package can be used without loading MediaPipe.
"""

from hand_tracking.detection.fingertip_extractor import extract_fingertips, fingertips_from_landmarks, select_points
from hand_tracking.detection.landmark_processor import HandAssignment, LandmarkProcessor, build_hand, label_to_side

_LAZY = {"HandDetector", "MediaPipeHandDetector", "RawDetection", "resolve_model_path"}

__all__ = [
    "HandAssignment",
    "HandDetector",
    "LandmarkProcessor",
    "MediaPipeHandDetector",
    "RawDetection",
    "build_hand",
    "extract_fingertips",
    "fingertips_from_landmarks",
    "label_to_side",
    "resolve_model_path",
    "select_points",
]


def __getattr__(name: str):
    if name in _LAZY:
        from hand_tracking.detection import hand_detector

        value = getattr(hand_detector, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'hand_tracking.detection' has no attribute {name!r}")
