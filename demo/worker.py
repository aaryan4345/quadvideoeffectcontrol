"""Background worker: camera -> engine -> renderer, off the GUI thread.

The GUI never calls the engine directly. It sends requests (config changes,
camera switch, reset) which the worker applies between frames, so the engine
is only ever used from the worker's thread (as the engine requires).

Display back-pressure: a rendered frame is sent to the GUI only after the GUI
has shown the previous one (``frame_consumed()``). Tracking still runs on every
camera frame; only drawing/display frames are skipped if the GUI is slow.
"""

from __future__ import annotations

import dataclasses
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from hand_tracking import (
    CameraConfig,
    CameraDisconnectedError,
    CameraError,
    CameraManager,
    EngineConfig,
    FrameResult,
    HandTrackingEngine,
    HandTrackingError,
    RenderConfig,
    Renderer,
)


def to_qimage(image: np.ndarray) -> QImage:
    """Copy a BGR, BGRA or grayscale ``uint8`` array into a new ``QImage``."""
    image = np.ascontiguousarray(image)
    h, w = image.shape[:2]
    if image.ndim == 2:
        fmt = QImage.Format.Format_Grayscale8
    elif image.shape[2] == 3:
        fmt = QImage.Format.Format_BGR888
    elif image.shape[2] == 4:
        image = np.ascontiguousarray(image[..., [2, 1, 0, 3]])  # BGRA -> RGBA
        fmt = QImage.Format.Format_RGBA8888
    else:
        raise ValueError(f"unsupported image shape {image.shape}")
    return QImage(image.data, w, h, image.strides[0], fmt).copy()  # copy: owns its pixels


@dataclass(frozen=True)
class DemoFrame:
    """What the GUI receives for one displayed frame."""

    picture: QImage          # rendered view
    frame: np.ndarray        # original camera frame (un-mirrored), for saving
    result: FrameResult
    camera_fps: float | None
    dropped_display_frames: int


EngineFactory = Callable[[EngineConfig], HandTrackingEngine]
CameraFactory = Callable[[CameraConfig], CameraManager]


class EngineWorker(QObject):
    frame_ready = Signal(object)        # DemoFrame
    error = Signal(str)                 # human-readable problem
    info = Signal(str)                  # human-readable notice
    running_changed = Signal(bool)

    def __init__(
        self,
        engine_config: EngineConfig,
        camera_config: CameraConfig,
        render_config: RenderConfig,
        *,
        engine_factory: EngineFactory | None = None,
        camera_factory: CameraFactory | None = None,
    ) -> None:
        super().__init__()
        self._engine_config = engine_config
        self._camera_config = camera_config
        self._renderer = Renderer(render_config)
        self._engine_factory = engine_factory or (lambda cfg: HandTrackingEngine(cfg))
        self._camera_factory = camera_factory or (lambda cfg: CameraManager(cfg))
        self._requests: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        self._consumed = threading.Event()
        self._consumed.set()
        self.frames_processed = 0

    # ---------------------------------------------- called from the GUI thread
    def request_config(self, **changes) -> None:
        """``smoothing=``, ``quadrilateral=`` and/or ``selection=`` config objects."""
        self._requests.put(("config", changes))

    def request_render(self, **changes) -> None:
        """``RenderConfig`` field changes, e.g. ``mirror_display=False``."""
        self._requests.put(("render", changes))

    def request_camera(self, camera_config: CameraConfig) -> None:
        self._requests.put(("camera", camera_config))

    def request_reset(self) -> None:
        self._requests.put(("reset", None))

    def frame_consumed(self) -> None:
        self._consumed.set()

    def stop(self) -> None:
        self._stop.set()

    # ---------------------------------------------- worker thread
    @Slot()
    def run(self, max_frames: int | None = None) -> None:
        engine = camera = None
        self.running_changed.emit(True)
        try:
            engine = self._engine_factory(self._engine_config)
            engine.start()
            camera = self._open_camera(self._camera_config)
            if camera is None:
                return
            dropped = 0
            while not self._stop.is_set():
                camera = self._apply_requests(engine, camera)
                if camera is None:
                    return
                try:
                    captured = camera.read()
                except CameraDisconnectedError:
                    self.error.emit("Camera disconnected. Trying to reconnect...")
                    try:
                        camera.reconnect()
                    except CameraError as exc:
                        self.error.emit(f"Could not reconnect the camera: {exc}")
                        return
                    engine.reset()
                    self.info.emit("Camera reconnected.")
                    continue
                result = engine.process_frame(captured.image, captured.timestamp_ms)
                result = dataclasses.replace(
                    result, timings=dataclasses.replace(result.timings, capture_ms=captured.capture_ms))
                self.frames_processed += 1
                if self._consumed.is_set():
                    self._consumed.clear()
                    picture = to_qimage(self._renderer.render(captured.image, result))
                    self.frame_ready.emit(DemoFrame(picture, captured.image, result, camera.measured_fps, dropped))
                else:
                    dropped += 1
                if max_frames is not None and self.frames_processed >= max_frames:
                    return
        except HandTrackingError as exc:  # missing model, bad config, camera open failure, ...
            self.error.emit(f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # never let the thread die silently
            self.error.emit(f"Unexpected error: {type(exc).__name__}: {exc}")
        finally:
            if engine is not None:
                engine.stop()
            if camera is not None:
                camera.close()
            self.running_changed.emit(False)

    def _open_camera(self, config: CameraConfig):
        camera = self._camera_factory(config)
        try:
            camera.open()
        except CameraError as exc:
            self.error.emit(f"Could not open camera {config.index}: {exc}")
            return None
        return camera

    def _apply_requests(self, engine: HandTrackingEngine, camera):
        while True:
            try:
                kind, payload = self._requests.get_nowait()
            except queue.Empty:
                return camera
            if kind == "config":
                engine.update_config(**payload)
            elif kind == "render":
                self._renderer.update_config(**payload)
            elif kind == "reset":
                engine.reset()
            elif kind == "camera":
                camera.close()
                self._camera_config = payload
                camera = self._open_camera(payload)
                engine.reset()
                if camera is None:
                    return None
                self.info.emit(f"Switched to camera {payload.index} ({payload.width}x{payload.height}).")
