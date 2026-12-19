"""Demo window tests: real QThread + worker, fake camera and detector, offscreen Qt (no display)."""

from __future__ import annotations

import time

import pytest

pytest.importorskip("PySide6")

import demo.interface as interface  # noqa: E402
from demo.interface import PRESETS, MainWindow  # noqa: E402
from demo.worker import EngineWorker  # noqa: E402
from hand_tracking import CameraConfig, FingertipId, HandTrackingEngine  # noqa: E402
from tests.fakes import FakeHandDetector, user_left, user_right  # noqa: E402
from tests.test_demo_worker import FakeCamera  # noqa: E402


def wait_until(app, condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(interface, "EXPORT_DIR", tmp_path / "exports")
    state = {"camera_kwargs": {}, "workers": []}

    def worker_factory(engine_config, camera_config, render_config):
        detector = FakeHandDetector([[user_left(), user_right()]])
        worker = EngineWorker(engine_config, camera_config, render_config,
                              engine_factory=lambda cfg: HandTrackingEngine(cfg, detector=detector),
                              camera_factory=lambda cfg: FakeCamera(cfg, **state["camera_kwargs"]))
        state["workers"].append(worker)
        return worker

    win = MainWindow(CameraConfig(width=320, height=240), worker_factory=worker_factory, autostart=False)
    win.state = state
    yield win
    win.close()


def test_start_shows_frames_and_status(qapp, window):
    window.start()
    assert wait_until(qapp, lambda: window._last is not None)
    assert window.video.pixmap() is not None and not window.video.pixmap().isNull()
    assert "QUADRILATERAL_VALID" in window.state_label.text()
    assert "FPS" in window.perf_label.text()
    # default demo config enables cut-out and perspective previews
    assert wait_until(qapp, lambda: window.perspective_view.pixmap() is not None
                      and not window.perspective_view.pixmap().isNull())
    window.stop()
    assert window._worker is None and window.start_button.text() == "Start"


def test_preset_and_custom_fingertips(qapp, window):
    window.preset_combo.setCurrentText("Thumbs + middle")
    assert window._engine_config.quadrilateral.fingertips == PRESETS["Thumbs + middle"]
    window.corner_combos[0].setCurrentIndex(window.corner_combos[0].findData(FingertipId.RIGHT_RING))
    assert window.preset_combo.currentText() == "Custom"
    assert window._engine_config.quadrilateral.fingertips[0] is FingertipId.RIGHT_RING
    before = window._engine_config.quadrilateral
    window.corner_combos[1].setCurrentIndex(window.corner_combos[1].findData(FingertipId.RIGHT_RING))  # duplicate
    assert window._engine_config.quadrilateral == before  # not applied
    assert "Not applied" in window.message.text()


def test_live_changes_reach_running_worker(qapp, window):
    window.start()
    assert wait_until(qapp, lambda: window._last is not None)
    window.sel_mask.setChecked(True)
    window.mirror_box.setChecked(False)
    worker = window.state["workers"][-1]
    assert wait_until(qapp, lambda: window._last.result.selection is not None
                      and window._last.result.selection.mask is not None)
    assert wait_until(qapp, lambda: worker._renderer.config.mirror_display is False)
    window.stop()


def test_save_outputs(qapp, window, tmp_path):
    assert window.save_outputs() is None  # nothing yet
    window.sel_mask.setChecked(True)
    window.start()
    assert wait_until(qapp, lambda: window._last is not None and window._last.result.selection is not None
                      and window._last.result.selection.mask is not None)
    folder = window.save_outputs()
    names = sorted(p.name.split("_", 3)[-1] for p in folder.glob("*.png"))
    assert names == ["cutout.png", "mask.png", "perspective.png", "view.png"]
    window.stop()


def test_camera_failure_shown_and_resets_button(qapp, window):
    window.state["camera_kwargs"] = {"fail_open": True}
    window.start()
    assert wait_until(qapp, lambda: window._worker is None)
    assert "Could not open camera" in window.message.text()
    assert window.start_button.text() == "Start"


def test_main_parses_arguments():
    from demo.main import parse_args

    args = parse_args(["--camera", "1", "--width", "640", "--height", "480", "--no-autostart"])
    assert (args.camera, args.width, args.height, args.no_autostart) == (1, 640, 480, True)


def test_effect_picker_and_shortcuts_reach_the_renderer(qapp, window):
    names = list(interface.effect_names())
    assert window.effect_combo.currentData() == interface.DEFAULT_EFFECT
    window.start()
    assert wait_until(qapp, lambda: window._last is not None)
    renderer = window._worker._renderer
    window.effect_combo.setCurrentIndex(names.index("pencil"))
    assert wait_until(qapp, lambda: renderer.config.effect == "pencil")
    window.step_effect(1)
    assert wait_until(qapp, lambda: renderer.config.effect == names[names.index("pencil") + 1])
    window.effect_combo.setCurrentIndex(0)
    window.step_effect(-1)                      # wraps round to the last effect
    assert wait_until(qapp, lambda: renderer.config.effect == names[-1])
    window.stop()
