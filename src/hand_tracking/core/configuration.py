"""Configuration data classes.

Every config validates itself when created and raises ``ConfigurationError``
with a readable message. Further config classes (selection, engine) are added in later phases.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from hand_tracking.core.exceptions import ConfigurationError
from hand_tracking.core.models import FingertipId

CameraBackend = Literal["auto", "any", "avfoundation", "dshow", "msmf", "v4l2"]
_BACKENDS = ("auto", "any", "avfoundation", "dshow", "msmf", "v4l2")


@dataclass(frozen=True)
class CameraConfig:
    """Settings for ``CameraManager``.

    Attributes:
        index: OpenCV camera index (0 is usually the built-in camera).
        width, height: requested frame size in pixels. The camera may choose a
            different size; ``CameraManager.actual_resolution`` reports what it
            really delivers. ``None`` keeps the camera's default.
        fps: requested capture rate. Many cameras ignore this. ``None`` keeps
            the default. Processing rate limits belong to the engine, not here.
        backend: OpenCV capture backend. ``"auto"`` picks AVFoundation on macOS
            and OpenCV's default elsewhere.
        open_timeout_s: how long ``open()`` waits for the first frame.
        max_consecutive_failures: failed reads in a row before ``read()``
            raises ``CameraDisconnectedError``.
        retry_delay_s: pause between failed read attempts.
    """

    index: int = 0
    width: int | None = 1280
    height: int | None = 720
    fps: float | None = None
    backend: CameraBackend = "auto"
    open_timeout_s: float = 5.0
    max_consecutive_failures: int = 30
    retry_delay_s: float = 0.01

    def __post_init__(self) -> None:
        if not isinstance(self.index, int) or self.index < 0:
            raise ConfigurationError(f"camera index must be an integer >= 0, got {self.index!r}")
        for name in ("width", "height"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value <= 0):
                raise ConfigurationError(f"{name} must be a positive integer or None, got {value!r}")
        if self.fps is not None and self.fps <= 0:
            raise ConfigurationError(f"fps must be positive or None, got {self.fps!r}")
        if self.backend not in _BACKENDS:
            raise ConfigurationError(f"backend must be one of {_BACKENDS}, got {self.backend!r}")
        if self.open_timeout_s <= 0:
            raise ConfigurationError(f"open_timeout_s must be positive, got {self.open_timeout_s!r}")
        if not isinstance(self.max_consecutive_failures, int) or self.max_consecutive_failures < 1:
            raise ConfigurationError(
                f"max_consecutive_failures must be an integer >= 1, got {self.max_consecutive_failures!r}"
            )
        if self.retry_delay_s < 0:
            raise ConfigurationError(f"retry_delay_s must be >= 0, got {self.retry_delay_s!r}")


RunningMode = Literal["video", "image"]
Delegate = Literal["cpu", "gpu"]
MODEL_ENV_VAR = "HAND_TRACKING_MODEL"
MODEL_FILENAME = "hand_landmarker.task"


@dataclass(frozen=True)
class DetectionConfig:
    """Settings for the MediaPipe hand landmark detector.

    Attributes:
        model_path: path to ``hand_landmarker.task``. ``None`` searches, in
            order: the ``HAND_TRACKING_MODEL`` environment variable,
            ``./models/`` in the current folder, and ``models/`` in this
            project's folder.
        num_hands: maximum hands to detect (1 or 2).
        min_hand_detection_confidence: palm detector threshold, 0..1.
        min_hand_presence_confidence: below this, a tracked hand is re-detected, 0..1.
        min_tracking_confidence: frame-to-frame tracking threshold, 0..1.
        running_mode: ``"video"`` for a stream of related frames (uses tracking
            between frames, needs increasing timestamps) or ``"image"`` for
            unrelated still images (detects from scratch each time).
        delegate: ``"cpu"`` (default) or ``"gpu"``. On an Apple M5 the GPU (Metal)
            works but was measured slower than 4 CPU threads (Phase 13).
        cpu_num_threads: CPU threads for inference. Default: 4, or fewer on a
            machine with fewer cores (measured fastest in Phase 13: detection with
            real hands 7.2 ms vs 10.1 ms with MediaPipe's own default). ``None``
            lets MediaPipe decide.
    """

    model_path: str | None = None
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    running_mode: RunningMode = "video"
    delegate: Delegate = "cpu"
    cpu_num_threads: int | None = field(default_factory=lambda: default_cpu_threads())

    def __post_init__(self) -> None:
        if self.num_hands not in (1, 2):
            raise ConfigurationError(f"num_hands must be 1 or 2, got {self.num_hands!r}")
        for name in ("min_hand_detection_confidence", "min_hand_presence_confidence", "min_tracking_confidence"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise ConfigurationError(f"{name} must be between 0 and 1, got {value!r}")
        if self.running_mode not in ("video", "image"):
            raise ConfigurationError(f"running_mode must be 'video' or 'image', got {self.running_mode!r}")
        if self.delegate not in ("cpu", "gpu"):
            raise ConfigurationError(f"delegate must be 'cpu' or 'gpu', got {self.delegate!r}")
        if self.cpu_num_threads is not None and (not isinstance(self.cpu_num_threads, int) or self.cpu_num_threads < 1):
            raise ConfigurationError(f"cpu_num_threads must be a positive integer or None, got {self.cpu_num_threads!r}")


def default_cpu_threads() -> int:
    """4 detection threads, or the number of CPU cores if that is smaller."""
    return max(1, min(4, os.cpu_count() or 1))


SmoothingMethod = Literal["one_euro", "ema", "none"]


@dataclass(frozen=True)
class SmoothingConfig:
    """Stabilisation, hand identity and loss handling.

    Smoothing runs on normalized coordinates (fractions of the frame), so the
    same settings behave the same at any resolution.

    Attributes:
        method: ``"one_euro"`` (adaptive, default), ``"ema"`` or ``"none"``.
        min_cutoff: One Euro cutoff (Hz) when the hand is still. Lower =
            smoother but laggier when moving slowly.
        beta: One Euro speed coefficient. Higher = less lag during fast moves.
            Units are per (frame-widths per second), see ``smoothing.py``.
        d_cutoff: One Euro cutoff (Hz) for the speed estimate.
        alpha: EMA weight of the new value, 0 < alpha <= 1 (1 = no smoothing).
        hold_frames, hold_ms: a hand that disappears is kept as ``HELD`` for at
            most this many frames AND milliseconds, then becomes ``LOST``.
        lost_display_ms: how long after becoming LOST the state still reports
            ``TRACKING_LOST`` (instead of ``NO_HANDS`` / fewer hands).
        handedness_switch_frames: a single hand whose label flips while it
            stays where the other side's hand was must keep the new label this
            many frames in a row before the flip is accepted.
        max_switch_distance: how close (normalized wrist distance) a hand must be
            to a track's last position to be treated as the same hand.
        jump_reset_distance: if a hand's wrist jumps further than this
            (normalized) between frames, the filter restarts instead of sliding.
    """

    method: SmoothingMethod = "one_euro"
    min_cutoff: float = 0.5
    beta: float = 40.0
    d_cutoff: float = 1.0
    alpha: float = 0.5
    hold_frames: int = 3
    hold_ms: float = 150.0
    lost_display_ms: float = 500.0
    handedness_switch_frames: int = 3
    max_switch_distance: float = 0.15
    jump_reset_distance: float = 0.25

    def __post_init__(self) -> None:
        if self.method not in ("one_euro", "ema", "none"):
            raise ConfigurationError(f"method must be 'one_euro', 'ema' or 'none', got {self.method!r}")
        for name in ("min_cutoff", "d_cutoff"):
            if getattr(self, name) <= 0:
                raise ConfigurationError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.beta < 0:
            raise ConfigurationError(f"beta must be >= 0, got {self.beta!r}")
        if not 0 < self.alpha <= 1:
            raise ConfigurationError(f"alpha must be in (0, 1], got {self.alpha!r}")
        for name in ("hold_frames", "handedness_switch_frames"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ConfigurationError(f"{name} must be an integer >= 0, got {value!r}")
        for name in ("hold_ms", "lost_display_ms"):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        for name in ("max_switch_distance", "jump_reset_distance"):
            if getattr(self, name) <= 0:
                raise ConfigurationError(f"{name} must be positive, got {getattr(self, name)!r}")


DEFAULT_QUAD_FINGERTIPS = (
    FingertipId.LEFT_THUMB,
    FingertipId.LEFT_INDEX,
    FingertipId.RIGHT_THUMB,
    FingertipId.RIGHT_INDEX,
)


@dataclass(frozen=True)
class QuadrilateralConfig:
    """Which fingertips form the quadrilateral and how strictly it is validated.

    Attributes:
        enabled: build a quadrilateral each frame.
        fingertips: the four fingertips used, in any order (corners are
            re-ordered geometrically). Default: both thumbs and both index tips.
        min_area_px: smallest valid area in square pixels.
        min_area_fraction: smallest valid area as a fraction of the frame (0 = off).
        min_vertex_distance_px: corners closer than this count as duplicates.
        collinear_tolerance_px: a corner closer than this to the line through
            two others makes the shape degenerate.
        allow_non_convex: accept a quadrilateral with a dent (one corner inside
            the triangle of the other three).
        allow_out_of_bounds: accept corners outside the frame (the selection is
            then clipped to the frame).
    """

    enabled: bool = True
    fingertips: tuple[FingertipId, FingertipId, FingertipId, FingertipId] = DEFAULT_QUAD_FINGERTIPS
    min_area_px: float = 400.0
    min_area_fraction: float = 0.0
    min_vertex_distance_px: float = 5.0
    collinear_tolerance_px: float = 3.0
    allow_non_convex: bool = False
    allow_out_of_bounds: bool = False

    def __post_init__(self) -> None:
        tips = tuple(self.fingertips)
        if len(tips) != 4 or not all(isinstance(t, FingertipId) for t in tips):
            raise ConfigurationError(f"fingertips must be four FingertipId values, got {self.fingertips!r}")
        if len(set(tips)) != 4:
            raise ConfigurationError(f"fingertips must be four different fingertips, got {[t.name for t in tips]}")
        object.__setattr__(self, "fingertips", tips)
        if self.min_area_px < 0:
            raise ConfigurationError(f"min_area_px must be >= 0, got {self.min_area_px!r}")
        if not 0 <= self.min_area_fraction < 1:
            raise ConfigurationError(f"min_area_fraction must be in [0, 1), got {self.min_area_fraction!r}")
        for name in ("min_vertex_distance_px", "collinear_tolerance_px"):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"{name} must be >= 0, got {getattr(self, name)!r}")


@dataclass(frozen=True)
class SelectionConfig:
    """Optional image outputs for a valid quadrilateral (all off by default).

    Attributes:
        mask: produce a full-frame ``uint8`` mask (255 inside, 0 outside).
        extract_region: produce a BGRA cut-out of the bounding rectangle with
            alpha 0 (and black colour) outside the quadrilateral.
        perspective: produce a perspective-corrected rectangular image.
        perspective_size: ``(width, height)`` of that image; ``None`` uses the
            average lengths of opposite quadrilateral edges.
        perspective_max_side: upper limit for the automatic size (pixels).
    """

    mask: bool = False
    extract_region: bool = False
    perspective: bool = False
    perspective_size: tuple[int, int] | None = None
    perspective_max_side: int = 2048

    def __post_init__(self) -> None:
        if self.perspective_size is not None:
            size = tuple(self.perspective_size)
            if len(size) != 2 or not all(isinstance(v, int) and v > 0 for v in size):
                raise ConfigurationError(f"perspective_size must be two positive integers, got {self.perspective_size!r}")
            object.__setattr__(self, "perspective_size", size)
        if not isinstance(self.perspective_max_side, int) or self.perspective_max_side < 1:
            raise ConfigurationError(f"perspective_max_side must be a positive integer, got {self.perspective_max_side!r}")

    @property
    def any_enabled(self) -> bool:
        return self.mask or self.extract_region or self.perspective


@dataclass(frozen=True)
class EngineConfig:
    """Everything ``HandTrackingEngine`` needs, in one validated object.

    Attributes:
        detection: model, number of hands, confidences, delegate. Changing it
            needs ``engine.restart(detection=...)`` (the model is reloaded).
        smoothing: filtering and hold/loss behaviour (changeable live).
        quadrilateral: which 4 fingertips and the validation thresholds;
            ``enabled=False`` skips geometry and selection (changeable live).
        selection: optional mask / cut-out / perspective (changeable live).
        color_order: channel order of the frames you pass in, ``"bgr"``
            (OpenCV) or ``"rgb"``. Cut-outs keep this order (BGRA or RGBA).
        input_is_mirrored: set ``True`` if you pass selfie-style mirrored
            frames; left/right labels are then swapped back so ``LEFT`` is
            still the user's real left hand. Coordinates are never flipped.
        keep_raw: also return the unsmoothed hands in ``FrameResult``.
    """

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    quadrilateral: QuadrilateralConfig = field(default_factory=QuadrilateralConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    color_order: Literal["bgr", "rgb"] = "bgr"
    input_is_mirrored: bool = False
    keep_raw: bool = False

    def __post_init__(self) -> None:
        for name, kind in (("detection", DetectionConfig), ("smoothing", SmoothingConfig),
                           ("quadrilateral", QuadrilateralConfig), ("selection", SelectionConfig)):
            if not isinstance(getattr(self, name), kind):
                raise ConfigurationError(f"{name} must be a {kind.__name__}, got {type(getattr(self, name)).__name__}")
        if self.color_order not in ("bgr", "rgb"):
            raise ConfigurationError(f"color_order must be 'bgr' or 'rgb', got {self.color_order!r}")
