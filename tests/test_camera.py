"""Camera manager tests using a fake capture device (no webcam needed).

The last test is marked ``camera`` and only runs with ``pytest -m camera``.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np
import pytest

from hand_tracking import (
    CameraConfig,
    CameraDisconnectedError,
    CameraError,
    CameraManager,
    CameraOpenError,
    ConfigurationError,
    list_cameras,
)


def make_image(width: int = 64, height: int = 48, value: int = 0) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


class FakeCapture:
    """Mimics cv2.VideoCapture. ``reads`` is a script: an image means success, None means failure."""

    def __init__(self, opened: bool = True, reads: Iterable[np.ndarray | None] = (), default=None):
        self.opened = opened
        self.reads = list(reads)
        self.default = default  # returned when the script is used up (None = keep failing)
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def read(self):
        image = self.reads.pop(0) if self.reads else self.default
        return (image is not None, image)

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def get(self, prop_id: int) -> float:
        return self.props.get(prop_id, 0.0)

    def release(self) -> None:
        self.released = True


def factory_for(*captures: FakeCapture):
    """Return a factory that hands out the given fakes in order and records calls."""
    queue = list(captures)
    calls: list[tuple[int, int]] = []

    def factory(index: int, backend_id: int):
        calls.append((index, backend_id))
        return queue.pop(0)

    factory.calls = calls  # type: ignore[attr-defined]
    return factory


FAST = dict(open_timeout_s=0.2, retry_delay_s=0.0)


# ----------------------------------------------------------------- config
@pytest.mark.parametrize(
    "kwargs",
    [
        {"index": -1},
        {"width": 0},
        {"height": -5},
        {"fps": 0},
        {"backend": "nonsense"},
        {"open_timeout_s": 0},
        {"max_consecutive_failures": 0},
        {"retry_delay_s": -1},
    ],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ConfigurationError):
        CameraConfig(**kwargs)


def test_default_config_is_valid():
    config = CameraConfig()
    assert (config.index, config.width, config.height) == (0, 1280, 720)


# ------------------------------------------------------------------- open
def test_open_sets_requested_properties_and_reports_actual_size():
    fake = FakeCapture(reads=[make_image(640, 480)], default=make_image(640, 480))
    camera = CameraManager(CameraConfig(index=2, width=1280, height=720, fps=30, **FAST),
                           capture_factory=factory_for(fake))
    camera.open()
    assert camera.is_open
    assert fake.props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert fake.props[cv2.CAP_PROP_FRAME_HEIGHT] == 720
    assert fake.props[cv2.CAP_PROP_FPS] == 30
    # The camera chose 640x480; we report what it really delivers.
    assert camera.actual_resolution == (640, 480)
    camera.close()


def test_open_passes_index_to_factory():
    factory = factory_for(FakeCapture(reads=[make_image()]))
    CameraManager(CameraConfig(index=3, **FAST), capture_factory=factory).open()
    assert factory.calls[0][0] == 3


def test_open_fails_when_device_does_not_open():
    fake = FakeCapture(opened=False)
    camera = CameraManager(CameraConfig(**FAST), capture_factory=factory_for(fake))
    with pytest.raises(CameraOpenError):
        camera.open()
    assert not camera.is_open
    assert fake.released


def test_open_fails_when_no_first_frame_arrives():
    fake = FakeCapture(reads=[], default=None)
    camera = CameraManager(CameraConfig(**FAST), capture_factory=factory_for(fake))
    with pytest.raises(CameraOpenError, match="no frame"):
        camera.open()
    assert fake.released
    assert not camera.is_open


def test_open_skips_invalid_frames_until_valid_one():
    bad = np.zeros((10, 10), dtype=np.uint8)  # grayscale: wrong shape
    fake = FakeCapture(reads=[None, bad, make_image(32, 24)])
    camera = CameraManager(CameraConfig(**FAST), capture_factory=factory_for(fake))
    camera.open()
    assert camera.actual_resolution == (32, 24)


def test_open_twice_is_harmless():
    factory = factory_for(FakeCapture(reads=[make_image()], default=make_image()))
    camera = CameraManager(CameraConfig(**FAST), capture_factory=factory)
    camera.open()
    camera.open()
    assert len(factory.calls) == 1


# ------------------------------------------------------------------- read
def test_read_before_open_raises():
    with pytest.raises(CameraError):
        CameraManager(CameraConfig(**FAST)).read()


def test_first_read_returns_the_frame_used_to_confirm_open():
    first, second = make_image(value=1), make_image(value=2)
    camera = CameraManager(CameraConfig(**FAST), capture_factory=factory_for(FakeCapture(reads=[first, second])))
    camera.open()
    assert camera.read().image is first
    assert camera.read().image is second


def test_frames_are_indexed_and_timestamps_strictly_increase():
    times = iter([1000, 1000, 1000, 1040])  # a clock that sometimes does not move
    camera = CameraManager(
        CameraConfig(**FAST),
        capture_factory=factory_for(FakeCapture(reads=[make_image()], default=make_image())),
        clock_ms=lambda: next(times),
    )
    camera.open()
    frames = [camera.read() for _ in range(4)]
    assert [f.frame_index for f in frames] == [0, 1, 2, 3]
    stamps = [f.timestamp_ms for f in frames]
    assert stamps == [1000, 1001, 1002, 1040]
    assert all(f.capture_ms >= 0 for f in frames)


def test_read_retries_transient_failures():
    fake = FakeCapture(reads=[make_image(), None, None, make_image(value=7)])
    camera = CameraManager(CameraConfig(max_consecutive_failures=5, **FAST), capture_factory=factory_for(fake))
    camera.open()
    camera.read()
    assert camera.read().image[0, 0, 0] == 7


def test_disconnection_raises_and_closes():
    fake = FakeCapture(reads=[make_image()], default=None)
    camera = CameraManager(CameraConfig(max_consecutive_failures=3, **FAST), capture_factory=factory_for(fake))
    camera.open()
    camera.read()
    with pytest.raises(CameraDisconnectedError):
        camera.read()
    assert not camera.is_open
    assert fake.released


def test_reconnect_after_disconnection():
    dead = FakeCapture(reads=[make_image()], default=None)
    alive = FakeCapture(reads=[make_image(value=9)], default=make_image(value=9))
    camera = CameraManager(CameraConfig(max_consecutive_failures=2, **FAST), capture_factory=factory_for(dead, alive))
    camera.open()
    camera.read()
    with pytest.raises(CameraDisconnectedError):
        camera.read()
    camera.reconnect(attempts=1, delay_s=0)
    assert camera.is_open
    assert camera.read().image[0, 0, 0] == 9


def test_reconnect_gives_up_after_attempts():
    camera = CameraManager(
        CameraConfig(**FAST),
        capture_factory=factory_for(FakeCapture(opened=False), FakeCapture(opened=False)),
    )
    with pytest.raises(CameraOpenError, match="2 attempts"):
        camera.reconnect(attempts=2, delay_s=0)


def test_timestamps_keep_increasing_across_reconnect():
    times = iter([500, 500, 400])  # clock goes backwards after reconnect
    camera = CameraManager(
        CameraConfig(**FAST),
        capture_factory=factory_for(
            FakeCapture(reads=[make_image()], default=make_image()),
            FakeCapture(reads=[make_image()], default=make_image()),
        ),
        clock_ms=lambda: next(times),
    )
    camera.open()
    a = camera.read()
    camera.reconnect(attempts=1, delay_s=0)
    b = camera.read()
    assert b.timestamp_ms > a.timestamp_ms
    assert b.frame_index == 0  # index restarts after reopening


def test_measured_fps():
    times = iter(range(0, 1000, 100))  # one frame every 100 ms
    camera = CameraManager(
        CameraConfig(**FAST),
        capture_factory=factory_for(FakeCapture(reads=[make_image()], default=make_image())),
        clock_ms=lambda: next(times),
    )
    camera.open()
    assert camera.measured_fps is None
    for _ in range(5):
        camera.read()
    assert camera.measured_fps == pytest.approx(10.0)


# ---------------------------------------------------------------- release
def test_context_manager_releases():
    fake = FakeCapture(reads=[make_image()], default=make_image())
    with CameraManager(CameraConfig(**FAST), capture_factory=factory_for(fake)) as camera:
        camera.read()
        assert camera.is_open
    assert fake.released
    assert not camera.is_open
    assert camera.actual_resolution is None


def test_context_manager_releases_on_exception():
    fake = FakeCapture(reads=[make_image()], default=make_image())
    with pytest.raises(RuntimeError):
        with CameraManager(CameraConfig(**FAST), capture_factory=factory_for(fake)):
            raise RuntimeError("application error")
    assert fake.released


def test_close_twice_is_harmless():
    camera = CameraManager(CameraConfig(**FAST), capture_factory=factory_for(FakeCapture(reads=[make_image()])))
    camera.open()
    camera.close()
    camera.close()
    assert not camera.is_open


# ----------------------------------------------------------- list_cameras
def test_list_cameras_reports_working_indices_and_releases_all():
    fakes = [
        FakeCapture(reads=[make_image(1280, 720)]),
        FakeCapture(opened=False),
        FakeCapture(reads=[None]),  # opens but gives no frame
        FakeCapture(reads=[make_image(640, 480)]),
    ]
    found = list_cameras(4, capture_factory=factory_for(*fakes))
    assert [(c.index, c.width, c.height) for c in found] == [(0, 1280, 720), (3, 640, 480)]
    assert all(f.released for f in fakes)


# ------------------------------------------------------------ real camera
@pytest.mark.camera
def test_real_camera_delivers_frames():
    with CameraManager(CameraConfig(index=0)) as camera:
        frames = [camera.read() for _ in range(30)]
    assert all(f.image.ndim == 3 and f.image.dtype == np.uint8 for f in frames)
    assert frames[-1].timestamp_ms > frames[0].timestamp_ms
