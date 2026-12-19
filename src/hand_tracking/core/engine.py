"""HandTrackingEngine: the whole pipeline behind one call per frame.

    frame -> detect -> landmarks -> track/smooth -> fingertips
          -> quadrilateral (optional) -> mask / cut-out / perspective (optional)
          -> status -> FrameResult (with per-stage timings)

The engine only wires existing components together. It accepts frames from any
source (webcam, video file, screenshots, another library); ``stream()`` is a
convenience loop for ``CameraManager``.

Example::

    from hand_tracking import HandTrackingEngine

    with HandTrackingEngine() as engine:
        result = engine.process_frame(bgr_frame)
        if result.left_hand:
            print(result.left_hand.index_tip.pixel)

Threading: one engine is meant to be used from one thread at a time (MediaPipe
video mode needs frames in time order). A second thread calling
``process_frame`` while one call is running gets a ``HandTrackingError``
instead of silently corrupting the tracker state.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Iterator
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from hand_tracking.core.configuration import (
    DetectionConfig,
    EngineConfig,
    QuadrilateralConfig,
    SelectionConfig,
    SmoothingConfig,
)
from hand_tracking.core.exceptions import EngineNotStartedError, HandTrackingError, InvalidFrameError
from hand_tracking.core.frames import validate_frame
from hand_tracking.core.models import (
    FrameResult,
    Quadrilateral,
    Selection,
    Timings,
    TrackingStatus,
    readonly,
)
from hand_tracking.core.timing import FpsMeter, now_ms
from hand_tracking.detection.fingertip_extractor import extract_fingertips, select_points
from hand_tracking.detection.landmark_processor import LandmarkProcessor
from hand_tracking.geometry.perspective_transform import warp_to_rectangle
from hand_tracking.geometry.quadrilateral import build_quadrilateral
from hand_tracking.selection.region_extractor import clipped_bounding_rect, extract_region
from hand_tracking.selection.selection_mask import create_mask
from hand_tracking.tracking.tracker import HandTracker
from hand_tracking.tracking.tracking_state import evaluate_status

if TYPE_CHECKING:
    from hand_tracking.camera.camera_manager import CameraManager
    from hand_tracking.detection.hand_detector import HandDetector


class HandTrackingEngine:
    """Detect, track and select with hands, one frame at a time.

    Args:
        config: all settings; defaults to ``EngineConfig()``.
        detector: optional object following the ``HandDetector`` protocol
            (``open``, ``close``, ``is_open``, ``detect``). Defaults to the
            MediaPipe detector built from ``config.detection``. Mainly for
            tests or for plugging in another hand model.
    """

    def __init__(self, config: EngineConfig | None = None, *, detector: "HandDetector | None" = None) -> None:
        self._config = config or EngineConfig()
        if not isinstance(self._config, EngineConfig):
            raise TypeError(f"config must be an EngineConfig, got {type(self._config).__name__}")
        self._custom_detector = detector
        self._detector: HandDetector | None = detector
        self._processor = LandmarkProcessor(self._config.input_is_mirrored)
        self._tracker = HandTracker(self._config.smoothing)
        self._fps = FpsMeter(30)
        self._busy = threading.Lock()
        self._frame_index = 0
        self._last_timestamp_ms: int | None = None
        self._last_size: tuple[int, int] | None = None
        self._last_result: FrameResult | None = None

    # ------------------------------------------------------------ lifecycle
    @property
    def config(self) -> EngineConfig:
        return self._config

    @property
    def is_running(self) -> bool:
        return self._detector is not None and self._detector.is_open

    @property
    def frames_processed(self) -> int:
        return self._frame_index

    @property
    def last_result(self) -> FrameResult | None:
        return self._last_result

    def start(self) -> None:
        """Load the model. Raises ``ModelNotFoundError`` if it cannot be found."""
        if self.is_running:
            return
        if self._detector is None:
            from hand_tracking.detection.hand_detector import MediaPipeHandDetector  # loads MediaPipe

            self._detector = MediaPipeHandDetector(self._config.detection)
        self._detector.open()

    def stop(self) -> None:
        """Release the model. Safe to call more than once."""
        if self._detector is not None:
            self._detector.close()

    def restart(self, detection: DetectionConfig | None = None) -> None:
        """Reload the detector, optionally with new detection settings; tracks are reset."""
        if detection is not None:
            if not isinstance(detection, DetectionConfig):
                raise TypeError("detection must be a DetectionConfig")
            self._config = dataclasses.replace(self._config, detection=detection)
        self.stop()
        if self._custom_detector is None:
            self._detector = None  # rebuilt from the (new) detection config
        self.reset()
        self.start()

    def __enter__(self) -> "HandTrackingEngine":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def update_config(
        self,
        *,
        smoothing: SmoothingConfig | None = None,
        quadrilateral: QuadrilateralConfig | None = None,
        selection: SelectionConfig | None = None,
    ) -> None:
        """Change settings live, without reloading the model. Applies from the next frame."""
        changes = {}
        for name, value, kind in (("smoothing", smoothing, SmoothingConfig),
                                  ("quadrilateral", quadrilateral, QuadrilateralConfig),
                                  ("selection", selection, SelectionConfig)):
            if value is not None:
                if not isinstance(value, kind):
                    raise TypeError(f"{name} must be a {kind.__name__}")
                changes[name] = value
        if not changes:
            return
        self._config = dataclasses.replace(self._config, **changes)
        if smoothing is not None:
            self._tracker.update_config(smoothing)

    def reset(self) -> None:
        """Forget tracked hands, filters and counters (e.g. after switching video source)."""
        self._tracker.reset()
        self._fps.reset()
        self._frame_index = 0
        self._last_size = None
        self._last_result = None

    def status(self) -> TrackingStatus:
        """Current headline status; ``INITIALIZING`` until the first frame is processed."""
        if self._last_result is None:
            return evaluate_status(initialized=False, left=None, right=None, fingertips={})
        return self._last_result.status

    # ------------------------------------------------------------ per frame
    def process_frame(self, frame: np.ndarray, timestamp_ms: int | None = None) -> FrameResult:
        """Run the full pipeline on one frame.

        Args:
            frame: ``uint8`` image ``(H, W, 3)`` in ``config.color_order``. Never modified.
                Any size; the size may change between frames (tracks are reset when it does).
            timestamp_ms: the frame's time in milliseconds, e.g. from ``CameraFrame`` or a
                video's position. ``None`` uses a monotonic clock. Timestamps that do not
                increase are bumped to previous + 1.

        Raises:
            EngineNotStartedError: before ``start()``.
            InvalidFrameError: wrong type, dtype, shape or an empty frame.
            HandTrackingError: if called concurrently from two threads.
        """
        if not self.is_running:
            raise EngineNotStartedError("engine is not started; call start() or use 'with HandTrackingEngine()'")
        validate_frame(frame)
        if not self._busy.acquire(blocking=False):
            raise HandTrackingError("process_frame is already running in another thread; "
                                    "use one engine per thread")
        try:
            return self._process(frame, timestamp_ms)
        finally:
            self._busy.release()

    def _process(self, frame: np.ndarray, timestamp_ms: int | None) -> FrameResult:
        cfg = self._config
        t_start = now_ms()
        height, width = frame.shape[:2]
        size = (width, height)
        if self._last_size is not None and size != self._last_size:
            self._tracker.reset()  # pixel geometry changed; old tracks would jump
        self._last_size = size
        ts = self._next_timestamp(timestamp_ms)

        t0 = now_ms()
        detections = self._detector.detect(frame, ts, cfg.color_order)
        t1 = now_ms()
        hands = self._processor.process(detections, size)
        t2 = now_ms()
        tracked = self._tracker.update(hands, ts, size)
        t3 = now_ms()
        fingertips = extract_fingertips(tracked.left, tracked.right)
        t4 = now_ms()

        quad: Quadrilateral | None = None
        quad_ms = None
        qcfg = cfg.quadrilateral
        if qcfg.enabled:
            quad = build_quadrilateral(select_points(fingertips, qcfg.fingertips), size, qcfg)
            quad_ms = now_ms() - t4

        selection, mask_ms, extraction_ms, perspective_ms = self._select(frame, quad)

        status = evaluate_status(
            initialized=True,
            left=tracked.left,
            right=tracked.right,
            fingertips=fingertips,
            selected=qcfg.fingertips,
            recently_lost=tracked.recently_lost,
            quadrilateral_enabled=qcfg.enabled,
            quadrilateral_valid=None if quad is None else quad.valid,
            quadrilateral_issue="" if quad is None else quad.message,
        )
        timings = Timings(
            detection_ms=t1 - t0,
            landmark_ms=t2 - t1,
            smoothing_ms=t3 - t2,
            fingertip_ms=t4 - t3,
            quadrilateral_ms=quad_ms,
            mask_ms=mask_ms,
            extraction_ms=extraction_ms,
            perspective_ms=perspective_ms,
            total_ms=now_ms() - t_start,
            fps=self._fps.tick(),
        )
        result = FrameResult(
            frame_index=self._frame_index,
            timestamp_ms=ts,
            frame_size=size,
            left_hand=tracked.left,
            right_hand=tracked.right,
            fingertips=MappingProxyType(dict(fingertips)),
            status=status,
            quadrilateral=quad,
            selection=selection,
            timings=timings,
            raw_left_hand=tracked.raw_left if cfg.keep_raw else None,
            raw_right_hand=tracked.raw_right if cfg.keep_raw else None,
        )
        self._frame_index += 1
        self._last_result = result
        return result

    def _select(self, frame: np.ndarray, quad: Quadrilateral | None):
        scfg = self._config.selection
        if quad is None or not quad.valid or quad.vertices is None or not scfg.any_enabled:
            return None, None, None, None
        height, width = frame.shape[:2]
        vertices = quad.vertices
        mask = region = warped = matrix = None
        mask_ms = extraction_ms = perspective_ms = None
        rect = clipped_bounding_rect(vertices, (width, height))
        if scfg.mask:
            t = now_ms()
            mask = readonly(create_mask((width, height), vertices))
            mask_ms = now_ms() - t
        if scfg.extract_region:
            t = now_ms()
            region, rect = extract_region(frame, vertices, mask)  # reuses the mask if computed
            readonly(region)
            extraction_ms = now_ms() - t
        if scfg.perspective:
            t = now_ms()
            warped, matrix = warp_to_rectangle(frame, vertices, scfg.perspective_size,
                                               max_side=scfg.perspective_max_side)
            readonly(warped)
            readonly(matrix)
            perspective_ms = now_ms() - t
        selection = Selection(bounding_rect=rect, mask=mask, region_bgra=region, warped=warped, warp_matrix=matrix)
        return selection, mask_ms, extraction_ms, perspective_ms

    def _next_timestamp(self, timestamp_ms: int | None) -> int:
        if timestamp_ms is None:
            ts = time.monotonic_ns() // 1_000_000
        else:
            if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, (int, np.integer, float)):
                raise InvalidFrameError(f"timestamp_ms must be a number, got {type(timestamp_ms).__name__}")
            ts = int(timestamp_ms)
        if self._last_timestamp_ms is not None and ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    # ------------------------------------------------------------ camera loop
    def stream(self, camera: "CameraManager", max_fps: float | None = None) -> Iterator[tuple[np.ndarray, FrameResult]]:
        """Read from ``camera``, process, and yield ``(frame, result)`` until the loop is broken.

        Opens the camera if needed (the caller still owns it and should close it).
        ``max_fps`` limits the rate by sleeping. ``Timings.capture_ms`` is filled.
        Camera errors (e.g. ``CameraDisconnectedError``) propagate to the caller.
        """
        if max_fps is not None and max_fps <= 0:
            raise ValueError("max_fps must be positive")
        if not camera.is_open:
            camera.open()
        min_interval = None if max_fps is None else 1.0 / max_fps
        while True:
            started = time.perf_counter()
            captured = camera.read()
            result = self.process_frame(captured.image, captured.timestamp_ms)
            result = dataclasses.replace(result, timings=dataclasses.replace(result.timings,
                                                                             capture_ms=captured.capture_ms))
            self._last_result = result
            yield captured.image, result
            if min_interval is not None:
                remaining = min_interval - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)


__all__ = ["HandTrackingEngine"]
