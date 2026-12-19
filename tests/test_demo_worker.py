"""Demo worker tests: fake camera and fake detector, run synchronously (no thread, no display)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from demo.worker import DemoFrame, EngineWorker, to_qimage  # noqa: E402
from hand_tracking import (  # noqa: E402
    CameraConfig,
    CameraDisconnectedError,
    CameraFrame,
    CameraOpenError,
    EngineConfig,
    HandTrackingEngine,
    ModelNotFoundError,
    QuadrilateralConfig,
    RenderConfig,
    SelectionConfig,
)
from tests.fakes import FakeHandDetector, user_left, user_right  # noqa: E402


class FakeCamera:
    def __init__(self, config, *, fail_open=False, disconnect_at=None, reconnect_ok=True):
        self.config = config
        self.fail_open = fail_open
        self.disconnect_at = disconnect_at
        self.reconnect_ok = reconnect_ok
        self.is_open = False
        self.reads = 0
        self.closed = 0
        self.measured_fps = 30.0

    def open(self):
        if self.fail_open:
            raise CameraOpenError("no device")
        self.is_open = True

    def close(self):
        self.closed += 1
        self.is_open = False

    def reconnect(self):
        if not self.reconnect_ok:
            raise CameraOpenError("still gone")
        self.disconnect_at = None
        self.is_open = True

    def read(self):
        self.reads += 1
        if self.disconnect_at is not None and self.reads == self.disconnect_at:
            raise CameraDisconnectedError("unplugged")
        w, h = self.config.width, self.config.height
        return CameraFrame(np.full((h, w, 3), 90, np.uint8), self.reads - 1, 1000 + self.reads * 33, 2.0)


def make_worker(script=None, camera_kwargs=None, engine_config=None, render_config=None):
    cameras = []

    def camera_factory(cfg):
        cameras.append(FakeCamera(cfg, **(camera_kwargs or {})))
        return cameras[-1]

    detector = FakeHandDetector(script if script is not None else [[user_left(), user_right()]])
    worker = EngineWorker(engine_config or EngineConfig(), CameraConfig(width=320, height=240),
                          render_config or RenderConfig(),
                          engine_factory=lambda cfg: HandTrackingEngine(cfg, detector=detector),
                          camera_factory=camera_factory)
    log = {"frames": [], "errors": [], "info": [], "running": []}
    worker.frame_ready.connect(lambda f: (log["frames"].append(f), worker.frame_consumed()))
    worker.error.connect(log["errors"].append)
    worker.info.connect(log["info"].append)
    worker.running_changed.connect(log["running"].append)
    return worker, log, cameras, detector


def test_to_qimage_formats(qapp):
    bgr = np.zeros((4, 5, 3), np.uint8)
    bgr[..., 0] = 255
    img = to_qimage(bgr)
    assert (img.width(), img.height()) == (5, 4) and img.pixelColor(0, 0).blue() == 255
    bgra = np.zeros((4, 5, 4), np.uint8)
    bgra[..., 2], bgra[..., 3] = 255, 128
    c = to_qimage(bgra).pixelColor(1, 1)
    assert (c.red(), c.alpha()) == (255, 128)
    assert to_qimage(np.zeros((3, 3), np.uint8)).width() == 3
    with pytest.raises(ValueError):
        to_qimage(np.zeros((3, 3, 2), np.uint8))


def test_runs_and_emits_frames(qapp):
    worker, log, cameras, _ = make_worker()
    worker.run(max_frames=5)
    assert log["running"] == [True, False] and log["errors"] == []
    assert len(log["frames"]) == 5
    frame = log["frames"][-1]
    assert isinstance(frame, DemoFrame)
    assert frame.result.quadrilateral_valid and frame.result.timings.capture_ms == 2.0
    assert (frame.picture.width(), frame.picture.height()) == (320, 240)
    assert frame.frame.shape == (240, 320, 3) and frame.camera_fps == 30.0
    assert cameras[0].closed >= 1


def test_display_frames_skipped_until_consumed(qapp):
    worker, log, _, _ = make_worker()
    worker.frame_ready.disconnect()
    received = []
    worker.frame_ready.connect(received.append)  # never calls frame_consumed()
    worker.run(max_frames=6)
    assert len(received) == 1 and worker.frames_processed == 6


def test_requests_applied_between_frames(qapp):
    worker, log, cameras, _ = make_worker()
    tips = QuadrilateralConfig().fingertips
    worker.request_config(selection=SelectionConfig(mask=True), quadrilateral=QuadrilateralConfig(fingertips=tips))
    worker.request_render(mirror_display=True)
    worker.request_reset()
    worker.run(max_frames=2)
    result = log["frames"][-1].result
    assert result.selection is not None and result.selection.mask is not None
    assert worker._renderer.config.mirror_display


def test_camera_switch(qapp):
    worker, log, cameras, _ = make_worker()
    worker.request_camera(CameraConfig(index=1, width=160, height=120))
    worker.run(max_frames=2)
    assert len(cameras) == 2 and cameras[0].closed >= 1
    assert log["frames"][-1].result.frame_size == (160, 120)
    assert any("Switched to camera 1" in m for m in log["info"])


def test_camera_open_failure_reported(qapp):
    worker, log, _, _ = make_worker(camera_kwargs={"fail_open": True})
    worker.run(max_frames=3)
    assert log["frames"] == [] and log["running"] == [True, False]
    assert any("Could not open camera" in e for e in log["errors"])


def test_disconnect_reconnect_and_give_up(qapp):
    worker, log, _, _ = make_worker(camera_kwargs={"disconnect_at": 2})
    worker.run(max_frames=3)
    assert any("disconnected" in e for e in log["errors"]) and "Camera reconnected." in log["info"]
    assert len(log["frames"]) == 3
    worker, log, _, _ = make_worker(camera_kwargs={"disconnect_at": 2, "reconnect_ok": False})
    worker.run(max_frames=5)
    assert any("Could not reconnect" in e for e in log["errors"]) and len(log["frames"]) == 1


def test_missing_model_reported_not_raised(qapp):
    def failing_engine(cfg):
        class Broken:
            def start(self):
                raise ModelNotFoundError("model missing; run scripts/download_model.py")

            def stop(self):
                pass
        return Broken()

    worker = EngineWorker(EngineConfig(), CameraConfig(), RenderConfig(),
                          engine_factory=failing_engine, camera_factory=lambda c: FakeCamera(c))
    errors, running = [], []
    worker.error.connect(errors.append)
    worker.running_changed.connect(running.append)
    worker.run(max_frames=1)
    assert errors and "ModelNotFoundError" in errors[0] and running == [True, False]


def test_stop_flag_ends_loop(qapp):
    worker, log, _, _ = make_worker()
    worker.frame_ready.connect(lambda f: worker.stop())
    worker.run()  # no max_frames: only stop() ends it
    assert len(log["frames"]) == 1 and log["running"] == [True, False]
