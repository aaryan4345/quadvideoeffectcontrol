"""Webcam management built on OpenCV ``VideoCapture``.

The rest of the engine never depends on this module: the engine accepts frames
from any source. ``CameraManager`` is a convenience for applications that want
frames from a local webcam.

Frames are returned exactly as the camera delivers them (BGR, un-mirrored).
Mirroring for display is a rendering concern, not a capture concern.

A ``CameraManager`` is not thread-safe; use it from one thread at a time.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from hand_tracking.core.configuration import CameraConfig
from hand_tracking.core.exceptions import CameraDisconnectedError, CameraError, CameraOpenError


class VideoCaptureLike(Protocol):
    """The part of ``cv2.VideoCapture`` this module uses (lets tests use a fake)."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, Any]: ...
    def set(self, prop_id: int, value: float) -> bool: ...
    def get(self, prop_id: int) -> float: ...
    def release(self) -> None: ...


CaptureFactory = Callable[[int, int], VideoCaptureLike]
"""Creates a capture from ``(camera_index, opencv_backend_id)``."""


@dataclass(frozen=True)
class CameraFrame:
    """One captured frame.

    Attributes:
        image: BGR ``uint8`` array of shape ``(height, width, 3)``. Owned by
            the caller; the manager never touches it again.
        frame_index: 0 for the first frame after ``open()``, counting up.
        timestamp_ms: capture time from a monotonic clock, in milliseconds.
            Strictly increasing for one manager, suitable for MediaPipe.
        capture_ms: time spent inside ``read()``, including any retries.
    """

    image: np.ndarray
    frame_index: int
    timestamp_ms: int
    capture_ms: float

    @property
    def size(self) -> tuple[int, int]:
        """``(width, height)`` in pixels."""
        return self.image.shape[1], self.image.shape[0]


@dataclass(frozen=True)
class CameraInfo:
    """A camera found by ``list_cameras``. OpenCV gives no camera names on macOS."""

    index: int
    width: int
    height: int


def resolve_backend(backend: str) -> int:
    """Map a ``CameraConfig.backend`` name to an OpenCV backend id."""
    if backend == "auto":
        return cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    names = {
        "any": "CAP_ANY",
        "avfoundation": "CAP_AVFOUNDATION",
        "dshow": "CAP_DSHOW",
        "msmf": "CAP_MSMF",
        "v4l2": "CAP_V4L2",
    }
    backend_id = getattr(cv2, names[backend], None)
    if backend_id is None:
        raise CameraError(f"OpenCV build has no {names[backend]} backend")
    return backend_id


def _default_factory(index: int, backend_id: int) -> VideoCaptureLike:
    return cv2.VideoCapture(index, backend_id)


def _is_valid_image(image: Any) -> bool:
    return (
        isinstance(image, np.ndarray)
        and image.ndim == 3
        and image.shape[2] == 3
        and image.shape[0] > 0
        and image.shape[1] > 0
        and image.dtype == np.uint8
    )


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class CameraManager:
    """Open a webcam, read frames, detect disconnection, and release it.

    Example::

        with CameraManager(CameraConfig(index=0, width=1280, height=720)) as camera:
            frame = camera.read()
            print(frame.size, camera.measured_fps)
    """

    def __init__(
        self,
        config: CameraConfig | None = None,
        *,
        capture_factory: CaptureFactory | None = None,
        clock_ms: Callable[[], int] = _monotonic_ms,
    ) -> None:
        self._config = config or CameraConfig()
        self._factory = capture_factory or _default_factory
        self._clock_ms = clock_ms
        self._capture: VideoCaptureLike | None = None
        self._actual_resolution: tuple[int, int] | None = None
        self._frame_index = 0
        self._last_timestamp_ms: int | None = None
        self._pending_first_frame: np.ndarray | None = None
        self._recent_timestamps: deque[int] = deque(maxlen=30)

    # ------------------------------------------------------------------ state
    @property
    def config(self) -> CameraConfig:
        return self._config

    @property
    def is_open(self) -> bool:
        return self._capture is not None

    @property
    def actual_resolution(self) -> tuple[int, int] | None:
        """``(width, height)`` of frames really delivered, or ``None`` if closed."""
        return self._actual_resolution

    @property
    def measured_fps(self) -> float | None:
        """Average capture rate over the last 30 frames, or ``None`` if too few."""
        if len(self._recent_timestamps) < 2:
            return None
        span_ms = self._recent_timestamps[-1] - self._recent_timestamps[0]
        if span_ms <= 0:
            return None
        return (len(self._recent_timestamps) - 1) * 1000.0 / span_ms

    # -------------------------------------------------------------- lifecycle
    def open(self) -> None:
        """Open the camera and wait for its first frame.

        Raises:
            CameraOpenError: the camera does not exist, permission was denied,
                or no frame arrived within ``config.open_timeout_s``.
        """
        if self.is_open:
            return
        cfg = self._config
        backend_id = resolve_backend(cfg.backend)
        capture = self._factory(cfg.index, backend_id)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise CameraOpenError(self._open_failure_message("could not be opened"))

        if cfg.width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        if cfg.height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        if cfg.fps is not None:
            capture.set(cv2.CAP_PROP_FPS, cfg.fps)

        deadline = time.monotonic() + cfg.open_timeout_s
        first: np.ndarray | None = None
        while time.monotonic() < deadline:
            ok, image = capture.read()
            if ok and _is_valid_image(image):
                first = image
                break
            time.sleep(max(cfg.retry_delay_s, 0.005))
        if first is None:
            capture.release()
            raise CameraOpenError(
                self._open_failure_message(f"opened but delivered no frame within {cfg.open_timeout_s:g} s")
            )

        self._capture = capture
        self._actual_resolution = (first.shape[1], first.shape[0])
        self._frame_index = 0
        self._recent_timestamps.clear()
        # The first frame is handed out by the first read() so nothing is wasted.
        self._pending_first_frame = first

    def close(self) -> None:
        """Release the camera. Safe to call more than once."""
        capture, self._capture = self._capture, None
        self._pending_first_frame = None
        self._actual_resolution = None
        if capture is not None:
            capture.release()

    def reconnect(self, attempts: int = 3, delay_s: float = 1.0) -> None:
        """Close and reopen the camera, trying up to ``attempts`` times.

        Raises:
            CameraOpenError: every attempt failed (the last error is chained).
        """
        self.close()
        last_error: CameraOpenError | None = None
        for attempt in range(attempts):
            try:
                self.open()
                return
            except CameraOpenError as error:
                last_error = error
                if attempt < attempts - 1:
                    time.sleep(delay_s)
        raise CameraOpenError(f"camera {self._config.index}: reconnect failed after {attempts} attempts") from last_error

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ reads
    def read(self) -> CameraFrame:
        """Return the next frame.

        Failed reads are retried up to ``config.max_consecutive_failures`` times.

        Raises:
            CameraError: the camera is not open.
            CameraDisconnectedError: the camera stopped delivering frames. The
                manager is closed; call ``reconnect()`` to try again.
        """
        if self._capture is None:
            raise CameraError("camera is not open; call open() first")
        start = time.perf_counter()

        if self._pending_first_frame is not None:
            image, self._pending_first_frame = self._pending_first_frame, None
        else:
            image = self._read_with_retries()

        self._actual_resolution = (image.shape[1], image.shape[0])
        timestamp_ms = self._clock_ms()
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1  # keep strictly increasing
        self._last_timestamp_ms = timestamp_ms
        self._recent_timestamps.append(timestamp_ms)

        frame = CameraFrame(
            image=image,
            frame_index=self._frame_index,
            timestamp_ms=timestamp_ms,
            capture_ms=(time.perf_counter() - start) * 1000.0,
        )
        self._frame_index += 1
        return frame

    def _read_with_retries(self) -> np.ndarray:
        assert self._capture is not None
        cfg = self._config
        for attempt in range(cfg.max_consecutive_failures):
            ok, image = self._capture.read()
            if ok and _is_valid_image(image):
                return image
            if attempt < cfg.max_consecutive_failures - 1 and cfg.retry_delay_s > 0:
                time.sleep(cfg.retry_delay_s)
        self.close()
        raise CameraDisconnectedError(
            f"camera {cfg.index} returned no frame {cfg.max_consecutive_failures} times in a row "
            "(unplugged, in use by another app, or permission revoked)"
        )

    def _open_failure_message(self, what: str) -> str:
        message = f"camera {self._config.index} {what}."
        if sys.platform == "darwin":
            message += (
                " Check that the camera exists (see list_cameras()), that no other app holds it, and that"
                " the app running Python has camera access in System Settings > Privacy & Security > Camera."
            )
        return message


def list_cameras(
    max_index: int = 4,
    backend: str = "auto",
    *,
    capture_factory: CaptureFactory | None = None,
) -> list[CameraInfo]:
    """Return cameras at indices ``0 .. max_index - 1`` that open and deliver a frame.

    Probing opens each camera briefly, which can take about a second per index
    and may turn on the camera light. Indices that fail are skipped.
    """
    factory = capture_factory or _default_factory
    backend_id = resolve_backend(backend)
    found: list[CameraInfo] = []
    for index in range(max_index):
        capture = factory(index, backend_id)
        try:
            if capture is None or not capture.isOpened():
                continue
            ok, image = capture.read()
            if ok and _is_valid_image(image):
                found.append(CameraInfo(index=index, width=image.shape[1], height=image.shape[0]))
        finally:
            if capture is not None:
                capture.release()
    return found
