"""Hand detector tests.

These use the real MediaPipe model on synthetic images (no webcam). Synthetic
images contain no hands, so they test the wrapper's behaviour, not detection
quality. Detection of real hands is tested with an optional saved photo
(``tests/data/hands_sample.jpg``) and with the live check script.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from hand_tracking import (
    ConfigurationError,
    DetectionConfig,
    EngineNotStartedError,
    InvalidFrameError,
    MediaPipeHandDetector,
    ModelNotFoundError,
    resolve_model_path,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = PROJECT_ROOT / "tests" / "data" / "hands_sample.jpg"


def blank(width=640, height=480):
    return np.zeros((height, width, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def detector():
    with MediaPipeHandDetector(DetectionConfig()) as d:
        yield d


# ----------------------------------------------------------------- config
@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_hands": 0},
        {"num_hands": 3},
        {"min_hand_detection_confidence": 1.5},
        {"min_hand_presence_confidence": -0.1},
        {"min_tracking_confidence": "high"},
        {"running_mode": "stream"},
        {"delegate": "tpu"},
        {"cpu_num_threads": 0},
    ],
)
def test_invalid_detection_config(kwargs):
    with pytest.raises(ConfigurationError):
        DetectionConfig(**kwargs)


# ------------------------------------------------------------- model path
def test_model_found_by_default():
    assert resolve_model_path().name == "hand_landmarker.task"


def test_explicit_missing_model_raises_with_help(tmp_path):
    with pytest.raises(ModelNotFoundError, match="hand_tracking.model_download"):
        resolve_model_path(tmp_path / "missing.task")


def test_env_var_is_searched_first(tmp_path, monkeypatch):
    fake = tmp_path / "custom.task"
    fake.write_bytes(b"x")
    monkeypatch.setenv("HAND_TRACKING_MODEL", str(fake))
    assert resolve_model_path() == fake.resolve()


def test_open_with_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        MediaPipeHandDetector(DetectionConfig(model_path=str(tmp_path / "none.task"))).open()


# -------------------------------------------------------------- lifecycle
def test_detect_before_open_raises():
    with pytest.raises(EngineNotStartedError):
        MediaPipeHandDetector().detect(blank())


def test_open_and_close_are_idempotent():
    d = MediaPipeHandDetector()
    d.open()
    d.open()
    assert d.is_open and d.model_path is not None
    d.close()
    d.close()
    assert not d.is_open


# ----------------------------------------------------------- frame checks
@pytest.mark.parametrize(
    "frame",
    [
        [[0, 0, 0]],
        np.zeros((48, 64, 3), dtype=np.float32),
        np.zeros((48, 64), dtype=np.uint8),
        np.zeros((48, 64, 4), dtype=np.uint8),
        np.zeros((0, 64, 3), dtype=np.uint8),
    ],
    ids=["list", "float", "gray", "four-channel", "empty"],
)
def test_invalid_frames_rejected(detector, frame):
    with pytest.raises(InvalidFrameError):
        detector.detect(frame)


def test_bad_color_order_rejected(detector):
    with pytest.raises(InvalidFrameError):
        detector.detect(blank(), color_order="hsv")


# ---------------------------------------------------- behaviour, no hands
def test_blank_frame_has_no_hands(detector):
    assert detector.detect(blank()) == []


def test_rgb_input_accepted(detector):
    assert detector.detect(blank(), color_order="rgb") == []


def test_input_frame_is_not_modified(detector):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    before = frame.copy()
    detector.detect(frame)
    detector.detect(frame, color_order="rgb")
    np.testing.assert_array_equal(frame, before)


def test_non_increasing_timestamps_are_tolerated(detector):
    for ts in (10_000, 10_000, 9_000, 10_001):
        detector.detect(blank(), timestamp_ms=ts)


def test_frame_size_may_change(detector):
    for size in ((640, 480), (1280, 720), (320, 240)):
        assert detector.detect(blank(*size)) == []


def test_image_mode_works():
    with MediaPipeHandDetector(DetectionConfig(running_mode="image")) as d:
        assert d.detect(blank()) == []


def test_non_contiguous_rgb_view_accepted(detector):
    view = blank(1280, 720)[:, ::2]  # a strided view
    assert not view.flags["C_CONTIGUOUS"]
    assert detector.detect(view, color_order="rgb") == []


# ------------------------------------------- conversion of MediaPipe output
def lm(x, y, z=0.0, visibility=None, presence=None):
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility, presence=presence)


def cat(name, score):
    return SimpleNamespace(category_name=name, score=score, index=0, display_name="")


def test_conversion_of_two_hands():
    hand_a = [lm(i / 100, 0.5, -i / 1000) for i in range(21)]
    hand_b = [lm(0.9, i / 100, 0.0, visibility=0.8, presence=0.9) for i in range(21)]
    world = [lm(0.01 * i, 0.0, 0.0) for i in range(21)]
    result = SimpleNamespace(
        hand_landmarks=[hand_a, hand_b],
        handedness=[[cat("Right", 0.97)], [cat("Left", 0.4), cat("Right", 0.6)]],
        hand_world_landmarks=[world, world],
    )
    a, b = MediaPipeHandDetector._convert(result)
    assert (a.label, a.score) == ("Right", pytest.approx(0.97))
    assert a.landmarks.shape == (21, 3) and a.landmarks.dtype == np.float32
    assert a.landmarks[8, 0] == pytest.approx(0.08)
    assert a.visibility is None and a.presence is None
    assert a.world_landmarks.shape == (21, 3)
    assert b.label == "Right"  # highest-scoring category wins
    assert b.visibility[0] == pytest.approx(0.8) and b.presence[0] == pytest.approx(0.9)


def test_conversion_skips_malformed_and_handles_missing_parts():
    result = SimpleNamespace(
        hand_landmarks=[[lm(0, 0)] * 5, [lm(0.5, 0.5)] * 21],
        handedness=[[cat("Left", 0.9)]],
        hand_world_landmarks=[],
    )
    (only,) = MediaPipeHandDetector._convert(result)
    assert only.label == "Unknown" and only.score == 0.0
    assert only.world_landmarks is None


# ------------------------------------------------------- real-hand sample
@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="no tests/data/hands_sample.jpg saved yet")
def test_sample_photo_with_hands():
    image = cv2.imread(str(SAMPLE_IMAGE))
    with MediaPipeHandDetector(DetectionConfig(running_mode="image")) as d:
        hands = d.detect(image)
    assert len(hands) >= 1
    for hand in hands:
        assert hand.label in ("Left", "Right")
        assert hand.landmarks.shape == (21, 3)
        assert np.all((hand.landmarks[:, :2] > -0.5) & (hand.landmarks[:, :2] < 1.5))


def test_default_cpu_threads_is_four_or_core_count(monkeypatch):
    import hand_tracking.core.configuration as configuration
    from hand_tracking import DetectionConfig

    assert DetectionConfig().cpu_num_threads == min(4, __import__("os").cpu_count() or 1)
    monkeypatch.setattr(configuration.os, "cpu_count", lambda: 2)
    assert DetectionConfig().cpu_num_threads == 2
    monkeypatch.setattr(configuration.os, "cpu_count", lambda: None)
    assert DetectionConfig().cpu_num_threads == 1
    assert DetectionConfig(cpu_num_threads=None).cpu_num_threads is None  # MediaPipe decides
