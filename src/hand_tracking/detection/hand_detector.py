"""Hand detection — the only module in the package that imports MediaPipe.

``MediaPipeHandDetector`` wraps MediaPipe's Tasks ``HandLandmarker`` and turns
its output into plain ``RawDetection`` objects (NumPy arrays and strings).
Everything above this layer works with ``RawDetection`` and never sees a
MediaPipe type, so the tracker can be replaced by changing only this file.

Handedness labels are returned exactly as MediaPipe gives them ("Left" /
"Right"). Correcting them for mirrored input is done later, in the landmark
processor, so this layer stays a faithful record of what the model said.

A detector is not thread-safe; use it from one thread at a time.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import cv2
import mediapipe as mp
import numpy as np

from hand_tracking.core.configuration import MODEL_ENV_VAR, MODEL_FILENAME, DetectionConfig
from hand_tracking.core.exceptions import EngineNotStartedError, InvalidFrameError, ModelNotFoundError
from hand_tracking.model_download import source_checkout_root
from hand_tracking.core.frames import validate_frame  # noqa: F401  (re-exported for compatibility)

NUM_LANDMARKS = 21
ColorOrder = Literal["bgr", "rgb"]

# src/hand_tracking/detection/hand_detector.py -> project root is three levels above "hand_tracking".


@dataclass(frozen=True)
class RawDetection:
    """One hand as reported by the detector, before any processing.

    Attributes:
        label: handedness label from the model, ``"Left"`` or ``"Right"``.
            Refers to the person's own hand for an un-mirrored image.
        score: handedness confidence, 0..1.
        landmarks: ``(21, 3)`` float32 array of normalized ``x, y, z``.
            x and y are fractions of image width and height (origin top-left);
            z is relative depth with the wrist as origin.
        world_landmarks: ``(21, 3)`` float32 array in metres, origin at the
            hand's centre, or ``None`` if not provided.
        visibility: ``(21,)`` float32 array, or ``None`` if the model leaves it empty.
        presence: ``(21,)`` float32 array, or ``None`` if the model leaves it empty.
    """

    label: str
    score: float
    landmarks: np.ndarray
    world_landmarks: np.ndarray | None
    visibility: np.ndarray | None
    presence: np.ndarray | None


class HandDetector(Protocol):
    """What the rest of the engine needs from a detector (lets tests use a fake)."""

    def open(self) -> None: ...
    def close(self) -> None: ...
    @property
    def is_open(self) -> bool: ...
    def detect(self, frame: np.ndarray, timestamp_ms: int | None = None,
               color_order: ColorOrder = "bgr") -> list[RawDetection]: ...


def resolve_model_path(model_path: str | os.PathLike[str] | None = None) -> Path:
    """Find the model file.

    Search order when ``model_path`` is ``None``: ``$HAND_TRACKING_MODEL``,
    ``./models/hand_landmarker.task``, then ``<project>/models/hand_landmarker.task``
    (only when running from this project's source checkout).

    Raises:
        ModelNotFoundError: no file found; the message lists every place tried.
    """
    if model_path is not None:
        candidates = [Path(model_path)]
    else:
        candidates = []
        env_value = os.environ.get(MODEL_ENV_VAR)
        if env_value:
            candidates.append(Path(env_value))
        candidates.append(Path.cwd() / "models" / MODEL_FILENAME)
        root = source_checkout_root()
        if root is not None:
            candidates.append(root / "models" / MODEL_FILENAME)

    for candidate in candidates:
        if candidate.expanduser().is_file():
            return candidate.expanduser().resolve()

    tried = "\n  ".join(str(c) for c in candidates)
    raise ModelNotFoundError(
        f"Hand landmark model not found. Tried:\n  {tried}\n"
        "Download it with:  python -m hand_tracking.model_download\n"
        f"or pass DetectionConfig(model_path=...) or set {MODEL_ENV_VAR}."
    )


def _to_array(points, fields: tuple[str, ...]) -> np.ndarray:
    return np.array([[getattr(p, f) for f in fields] for p in points], dtype=np.float32)


def _optional_array(points, field: str) -> np.ndarray | None:
    values = [getattr(p, field, None) for p in points]
    if any(v is None for v in values):
        return None
    return np.array(values, dtype=np.float32)


class MediaPipeHandDetector:
    """Detect up to two hands with MediaPipe ``HandLandmarker``.

    Example::

        with MediaPipeHandDetector(DetectionConfig()) as detector:
            detections = detector.detect(bgr_frame)
            for hand in detections:
                print(hand.label, hand.score, hand.landmarks[8])  # index fingertip
    """

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self._config = config or DetectionConfig()
        self._landmarker: mp.tasks.vision.HandLandmarker | None = None
        self._model_path: Path | None = None
        self._last_timestamp_ms: int | None = None

    @property
    def config(self) -> DetectionConfig:
        return self._config

    @property
    def is_open(self) -> bool:
        return self._landmarker is not None

    @property
    def model_path(self) -> Path | None:
        """Path of the loaded model, or ``None`` before ``open()``."""
        return self._model_path

    def open(self) -> None:
        """Load the model. Raises ``ModelNotFoundError`` if it cannot be found."""
        if self.is_open:
            return
        cfg = self._config
        model_path = resolve_model_path(cfg.model_path)
        vision = mp.tasks.vision
        delegate = mp.tasks.BaseOptions.Delegate.GPU if cfg.delegate == "gpu" else mp.tasks.BaseOptions.Delegate.CPU
        base_kwargs = {"model_asset_path": str(model_path), "delegate": delegate}
        if cfg.cpu_num_threads is not None:
            base_kwargs["cpu_num_threads"] = cfg.cpu_num_threads
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(**base_kwargs),
            running_mode=vision.RunningMode.VIDEO if cfg.running_mode == "video" else vision.RunningMode.IMAGE,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_hand_detection_confidence,
            min_hand_presence_confidence=cfg.min_hand_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._model_path = model_path
        self._last_timestamp_ms = None

    def close(self) -> None:
        """Release MediaPipe resources. Safe to call more than once."""
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            landmarker.close()

    def __enter__(self) -> "MediaPipeHandDetector":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def detect(self, frame: np.ndarray, timestamp_ms: int | None = None,
               color_order: ColorOrder = "bgr") -> list[RawDetection]:
        """Detect hands in one frame.

        Args:
            frame: ``uint8`` image ``(H, W, 3)``. Never modified.
            timestamp_ms: frame time in milliseconds (video mode). ``None`` uses
                a monotonic clock. Values that do not increase are bumped to
                previous + 1, because MediaPipe rejects them.
            color_order: ``"bgr"`` (OpenCV default) or ``"rgb"``.

        Returns:
            Zero, one or two ``RawDetection`` objects, in MediaPipe's order
            (which is **not** left-then-right).
        """
        if self._landmarker is None:
            raise EngineNotStartedError("detector is not open; call open() first")
        validate_frame(frame)
        if color_order == "bgr":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # new buffer
        elif color_order == "rgb":
            rgb = np.ascontiguousarray(frame)
        else:
            raise InvalidFrameError(f"color_order must be 'bgr' or 'rgb', got {color_order!r}")
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._config.running_mode == "image":
            result = self._landmarker.detect(image)
        else:
            result = self._landmarker.detect_for_video(image, self._next_timestamp(timestamp_ms))
        return self._convert(result)

    def _next_timestamp(self, timestamp_ms: int | None) -> int:
        ts = int(timestamp_ms) if timestamp_ms is not None else time.monotonic_ns() // 1_000_000
        if self._last_timestamp_ms is not None and ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    @staticmethod
    def _convert(result) -> list[RawDetection]:
        detections: list[RawDetection] = []
        world_all = getattr(result, "hand_world_landmarks", None) or []
        for i, landmarks in enumerate(result.hand_landmarks):
            if len(landmarks) != NUM_LANDMARKS:
                continue  # never expected; skip rather than pass on a malformed hand
            categories = result.handedness[i] if i < len(result.handedness) else []
            best = max(categories, key=lambda c: c.score) if categories else None
            world = world_all[i] if i < len(world_all) else None
            detections.append(
                RawDetection(
                    label=(best.category_name if best else "Unknown"),
                    score=float(best.score) if best else 0.0,
                    landmarks=_to_array(landmarks, ("x", "y", "z")),
                    world_landmarks=_to_array(world, ("x", "y", "z")) if world and len(world) == NUM_LANDMARKS else None,
                    visibility=_optional_array(landmarks, "visibility"),
                    presence=_optional_array(landmarks, "presence"),
                )
            )
        return detections
