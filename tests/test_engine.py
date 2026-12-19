"""HandTrackingEngine tests with a scripted fake detector (no camera, no model)."""

from __future__ import annotations

import dataclasses
import hashlib
import threading
from pathlib import Path

import numpy as np
import pytest

from hand_tracking import (
    CameraFrame,
    EngineConfig,
    EngineNotStartedError,
    FingertipId,
    FrameResult,
    HandSide,
    HandTrackingEngine,
    HandTrackingError,
    InvalidFrameError,
    PointStatus,
    QuadrilateralConfig,
    SelectionConfig,
    SmoothingConfig,
    TrackingState,
)
from tests.fakes import FakeHandDetector, user_left, user_right

W, H = 640, 480
BOTH = [user_left(), user_right()]
ALL_OUTPUTS = SelectionConfig(mask=True, extract_region=True, perspective=True)


def frame(width=W, height=H, value=None):
    if value is not None:
        return np.full((height, width, 3), value, np.uint8)
    yy, xx = np.mgrid[0:height, 0:width]
    return np.dstack([xx % 256, yy % 256, (xx + yy) % 256]).astype(np.uint8)


def engine_with(script, config=None):
    detector = FakeHandDetector(script)
    engine = HandTrackingEngine(config, detector=detector)
    engine.start()
    return engine, detector


def run(engine, n=1, start_ts=1000, step=33, image=None):
    result = None
    for i in range(n):
        result = engine.process_frame(frame() if image is None else image, start_ts + i * step)
    return result


# ============================================================ lifecycle
def test_process_before_start_raises():
    engine = HandTrackingEngine(detector=FakeHandDetector())
    with pytest.raises(EngineNotStartedError):
        engine.process_frame(frame())
    assert engine.status().state is TrackingState.INITIALIZING


def test_context_manager_starts_and_stops():
    detector = FakeHandDetector()
    with HandTrackingEngine(detector=detector) as engine:
        assert engine.is_running
        engine.process_frame(frame(), 0)
    assert not engine.is_running and detector.closed == 1
    with pytest.raises(EngineNotStartedError):
        engine.process_frame(frame())


def test_restart_reopens_detector_and_resets():
    engine, detector = engine_with([BOTH])
    run(engine, 3)
    engine.restart()
    assert detector.opened == 2 and detector.closed == 1
    assert engine.frames_processed == 0 and engine.last_result is None


def test_config_type_checked():
    with pytest.raises(TypeError):
        HandTrackingEngine(config="fast")  # type: ignore[arg-type]


# ============================================================ input validation
@pytest.mark.parametrize("bad", [
    np.zeros((H, W), np.uint8), np.zeros((H, W, 4), np.uint8), np.zeros((H, W, 3), np.float32),
    np.zeros((0, W, 3), np.uint8), "not an image",
])
def test_invalid_frames_rejected(bad):
    engine, detector = engine_with([[]])
    with pytest.raises(InvalidFrameError):
        engine.process_frame(bad)
    assert detector.calls == []  # rejected before detection


def test_invalid_timestamp_rejected():
    engine, _ = engine_with([[]])
    with pytest.raises(InvalidFrameError):
        engine.process_frame(frame(), "soon")  # type: ignore[arg-type]


# ============================================================ results
def test_no_hands():
    engine, _ = engine_with([[]])
    result = run(engine)
    assert isinstance(result, FrameResult)
    assert result.status.state is TrackingState.NO_HANDS
    assert result.left_hand is None and result.right_hand is None and result.hands == ()
    assert len(result.fingertips) == 10 and not any(t.valid for t in result.fingertips.values())
    assert result.quadrilateral is not None and not result.quadrilateral_valid
    assert result.selection is None
    assert result.frame_size == (W, H) and result.frame_index == 0


def test_both_hands_valid_quadrilateral():
    engine, _ = engine_with([BOTH])
    result = run(engine)
    assert result.status.state is TrackingState.QUADRILATERAL_VALID
    assert result.left_hand.side is HandSide.LEFT and result.right_hand.side is HandSide.RIGHT
    assert result.hand(HandSide.LEFT) is result.left_hand
    assert all(t.valid for t in result.fingertips.values())
    assert result.quadrilateral_valid
    tip = result.fingertip(FingertipId.LEFT_INDEX)
    assert tip.pixel == pytest.approx(result.left_hand.index_tip.pixel)
    assert result.selection is None  # nothing requested by default


def test_fingertips_mapping_is_read_only_and_result_frozen():
    engine, _ = engine_with([BOTH])
    result = run(engine)
    with pytest.raises(TypeError):
        result.fingertips[FingertipId.LEFT_THUMB] = None  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.frame_index = 5  # type: ignore[misc]


def test_one_hand_and_quad_disabled():
    engine, _ = engine_with([[user_left()]])
    assert run(engine).status.state is TrackingState.ONE_HAND_DETECTED
    cfg = EngineConfig(quadrilateral=QuadrilateralConfig(enabled=False))
    engine, _ = engine_with([BOTH], cfg)
    result = run(engine)
    assert result.quadrilateral is None and result.selection is None
    assert result.timings.quadrilateral_ms is None
    assert result.status.state is TrackingState.FINGERTIPS_AVAILABLE


def test_selection_outputs_and_frame_untouched():
    engine, _ = engine_with([BOTH], EngineConfig(selection=ALL_OUTPUTS))
    image = frame()
    before = hashlib.sha256(image.tobytes()).hexdigest()
    result = engine.process_frame(image, 0)
    assert hashlib.sha256(image.tobytes()).hexdigest() == before
    sel = result.selection
    assert sel.mask.shape == (H, W) and sel.region_bgra.shape[2] == 4 and sel.warped.ndim == 3
    for array in (sel.mask, sel.region_bgra, sel.warped):
        assert not np.shares_memory(array, image) and not array.flags.writeable
    t = result.timings
    assert None not in (t.mask_ms, t.extraction_ms, t.perspective_ms, t.quadrilateral_ms)
    x, y, w, h = sel.bounding_rect
    np.testing.assert_array_equal(sel.mask[y:y + h, x:x + w], sel.region_bgra[..., 3])


def test_selection_skipped_when_quad_invalid():
    tiny = [user_left(center=(0.5, 0.5), size=0.01), user_right(center=(0.5, 0.5), size=0.01)]
    engine, _ = engine_with([tiny], EngineConfig(selection=ALL_OUTPUTS))
    result = run(engine)
    assert not result.quadrilateral_valid and result.selection is None
    assert result.timings.mask_ms is None
    assert result.status.state is TrackingState.QUADRILATERAL_INVALID


def test_timings_are_consistent():
    engine, _ = engine_with([BOTH], EngineConfig(selection=ALL_OUTPUTS))
    results = [engine.process_frame(frame(), i * 33) for i in range(5)]
    t = results[-1].timings
    stages = [t.detection_ms, t.landmark_ms, t.smoothing_ms, t.fingertip_ms, t.quadrilateral_ms,
              t.mask_ms, t.extraction_ms, t.perspective_ms]
    assert all(s >= 0 for s in stages)
    assert t.total_ms >= sum(stages) - 1e-6
    assert results[0].timings.fps is None and t.fps is not None and t.fps > 0
    assert t.capture_ms is None  # only stream() fills it


# ============================================================ config handling
def test_color_order_and_mirroring_passed_through():
    engine, detector = engine_with([BOTH], EngineConfig(color_order="rgb"))
    run(engine)
    assert detector.calls[-1][1] == "rgb"
    mirrored, _ = engine_with([[user_left()]], EngineConfig(input_is_mirrored=True))
    result = run(mirrored)
    assert result.left_hand is None and result.right_hand is not None  # "Left" label swapped back


def test_update_config_live():
    engine, detector = engine_with([BOTH])
    first = run(engine)
    tips = (FingertipId.LEFT_THUMB, FingertipId.LEFT_MIDDLE, FingertipId.RIGHT_THUMB, FingertipId.RIGHT_MIDDLE)
    engine.update_config(quadrilateral=QuadrilateralConfig(fingertips=tips), selection=SelectionConfig(mask=True))
    second = run(engine, start_ts=2000)
    assert engine.config.quadrilateral.fingertips == tips
    assert second.selection is not None and second.selection.mask is not None
    assert not np.allclose(first.quadrilateral.vertices, second.quadrilateral.vertices)
    assert detector.opened == 1  # no model reload
    with pytest.raises(TypeError):
        engine.update_config(selection=QuadrilateralConfig())  # type: ignore[arg-type]


def test_update_smoothing_reaches_tracker():
    engine, _ = engine_with([BOTH])
    engine.update_config(smoothing=SmoothingConfig(method="none"))
    assert engine.config.smoothing.method == "none"
    assert engine._tracker.config.method == "none"


def test_keep_raw():
    engine, _ = engine_with([BOTH])
    assert run(engine).raw_left_hand is None
    engine, _ = engine_with([BOTH], EngineConfig(keep_raw=True))
    result = run(engine)
    assert result.raw_left_hand is not None and result.raw_right_hand is not None


# ============================================================ time and tracking
def test_timestamps_strictly_increasing_and_frame_index():
    engine, detector = engine_with([[]])
    results = [engine.process_frame(frame(), ts) for ts in (100, 100, 50, 200)]
    assert [r.timestamp_ms for r in results] == [100, 101, 102, 200]
    assert [c[0] for c in detector.calls] == [100, 101, 102, 200]
    assert [r.frame_index for r in results] == [0, 1, 2, 3]
    auto = engine.process_frame(frame())  # clock-based
    assert auto.timestamp_ms > 200


def test_hand_loss_goes_held_then_lost():
    script = [BOTH] + [[user_right()]] * 30
    engine, _ = engine_with(script)
    results = [engine.process_frame(frame(), i * 33) for i in range(31)]
    assert results[0].status.state is TrackingState.QUADRILATERAL_VALID
    assert results[1].left_hand.status is PointStatus.HELD
    assert results[1].status.state is TrackingState.TRACKING_LOST
    assert results[-1].left_hand is None
    assert results[-1].status.state is TrackingState.ONE_HAND_DETECTED


def test_frame_size_change_resets_tracks():
    engine, _ = engine_with([BOTH])
    run(engine, 3)
    small = engine.process_frame(frame(320, 240), 1000)
    assert small.frame_size == (320, 240)
    wrist = small.left_hand.wrist
    assert wrist.pixel == pytest.approx((wrist.normalized[0] * 320, wrist.normalized[1] * 240))
    assert small.left_hand.status is PointStatus.FRESH


def test_reset():
    engine, _ = engine_with([BOTH])
    run(engine, 5)
    engine.reset()
    assert engine.frames_processed == 0 and engine.last_result is None
    assert engine.status().state is TrackingState.INITIALIZING
    assert run(engine, start_ts=5000).frame_index == 0


def test_concurrent_calls_are_refused():
    entered, release = threading.Event(), threading.Event()

    def slow(index, image):
        if index == 0:
            entered.set()
            release.wait(5)
        return []

    engine, _ = engine_with(slow)
    errors = []
    worker = threading.Thread(target=lambda: engine.process_frame(frame(), 0))
    worker.start()
    assert entered.wait(5)
    try:
        engine.process_frame(frame(), 1)
    except HandTrackingError as exc:
        errors.append(exc)
    release.set()
    worker.join(5)
    assert len(errors) == 1
    assert engine.process_frame(frame(), 2).frame_index == 1  # usable again afterwards


# ============================================================ stream()
class FakeCamera:
    def __init__(self, frames=5):
        self.is_open = False
        self.remaining = frames
        self.index = 0

    def open(self):
        self.is_open = True

    def read(self):
        if self.remaining == 0:
            raise RuntimeError("camera ran out")
        self.remaining -= 1
        self.index += 1
        return CameraFrame(image=frame(), frame_index=self.index - 1, timestamp_ms=1000 + self.index * 33,
                           capture_ms=1.5)


def test_stream_yields_frames_with_capture_time():
    engine, detector = engine_with([BOTH])
    camera = FakeCamera()
    seen = []
    for image, result in engine.stream(camera):
        seen.append(result)
        if len(seen) == 3:
            break
    assert camera.is_open
    assert [r.timestamp_ms for r in seen] == [1033, 1066, 1099]
    assert all(r.timings.capture_ms == 1.5 for r in seen)
    assert engine.last_result is seen[-1]


def test_stream_propagates_camera_errors_and_validates_rate():
    engine, _ = engine_with([[]])
    with pytest.raises(RuntimeError):
        for _ in engine.stream(FakeCamera(frames=1)):
            pass
    with pytest.raises(ValueError):
        next(engine.stream(FakeCamera(), max_fps=0))


# ============================================================ real model (no hands)
MODEL = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


@pytest.mark.skipif(not MODEL.exists(), reason="model not downloaded")
def test_real_model_on_blank_frames():
    with HandTrackingEngine(EngineConfig(selection=ALL_OUTPUTS)) as engine:
        results = [engine.process_frame(frame(value=128), i * 33) for i in range(3)]
    assert all(r.status.state is TrackingState.NO_HANDS for r in results)
    assert results[-1].timings.detection_ms > 0
