"""PySide6 window for the demo. Uses only the public ``hand_tracking`` API via ``EngineWorker``.

Layout: camera view (left) with cut-out and perspective previews underneath;
control panel (right); status bar with state and performance.

Keyboard shortcuts:
  Space   start / stop          R       reset tracking
  M       mirror view on/off    Ctrl+S  save current outputs
  1-4     fingertip presets     Ctrl+Q  quit
  E       next effect           Shift+E previous effect
  0       effect off
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Slot
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from demo.worker import DemoFrame, EngineWorker, to_qimage
from hand_tracking import (
    CameraConfig,
    ConfigurationError,
    EngineConfig,
    FingertipId,
    QuadrilateralConfig,
    RenderConfig,
    SelectionConfig,
    SmoothingConfig,
    effect_label,
    effect_names,
    list_cameras,
)

EXPORT_DIR = Path(__file__).resolve().parent.parent / "data" / "exports"
DEFAULT_EFFECT = "cartoon"  # what the demo shows inside the quadrilateral at start
RESOLUTIONS = [(640, 480), (960, 540), (1280, 720), (1920, 1080)]
F = FingertipId
PRESETS = {
    "Thumbs + index (default)": (F.LEFT_THUMB, F.LEFT_INDEX, F.RIGHT_THUMB, F.RIGHT_INDEX),
    "Thumbs + middle": (F.LEFT_THUMB, F.LEFT_MIDDLE, F.RIGHT_THUMB, F.RIGHT_MIDDLE),
    "Index + middle": (F.LEFT_INDEX, F.LEFT_MIDDLE, F.RIGHT_INDEX, F.RIGHT_MIDDLE),
    "Thumbs + pinky": (F.LEFT_THUMB, F.LEFT_PINKY, F.RIGHT_THUMB, F.RIGHT_PINKY),
}
RENDER_LAYERS = [
    ("landmarks", "Landmarks"), ("connections", "Hand skeleton"), ("fingertips", "Fingertips"),
    ("fingertip_labels", "Fingertip labels"), ("coordinates", "Coordinates"),
    ("quadrilateral_outline", "Quadrilateral outline"), ("quadrilateral_fill", "Quadrilateral fill"),
    ("status_text", "Status text"), ("performance", "Performance"),
]


def tip_name(fid: FingertipId) -> str:
    return f"{fid.side.value.capitalize()} {fid.finger.value}"


def checkerboard(bgra: np.ndarray, cell: int = 10) -> np.ndarray:
    """Show transparency as a grey checkerboard (BGR result)."""
    h, w = bgra.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where(((yy // cell + xx // cell) % 2) == 0, 200, 130).astype(np.uint8)[..., None].repeat(3, 2)
    alpha = bgra[..., 3:4].astype(np.float32) / 255.0
    return (bgra[..., :3] * alpha + board * (1 - alpha)).astype(np.uint8)


class ImageView(QLabel):
    """A label that shows an image scaled to fit, keeping its proportions."""

    def __init__(self, placeholder: str, min_size: tuple[int, int]) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(*min_size)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#1e1e1e; color:#aaa;")
        self._image: QImage | None = None
        self._placeholder = placeholder

    def set_image(self, image: QImage | None) -> None:
        self._image = image
        self._refresh()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._image is None or self._image.isNull():
            self.setPixmap(QPixmap())
            self.setText(self._placeholder)
            return
        pixmap = QPixmap.fromImage(self._image).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pixmap)


class MainWindow(QMainWindow):
    def __init__(self, camera_config: CameraConfig | None = None, engine_config: EngineConfig | None = None,
                 *, worker_factory=None, autostart: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("Hand Tracking & Quadrilateral Selection — Demo")
        self.resize(1400, 860)
        self._camera_config = camera_config or CameraConfig(index=0, width=1280, height=720)
        self._engine_config = engine_config or EngineConfig(
            selection=SelectionConfig(extract_region=True, perspective=True))
        self._render_config = RenderConfig(mirror_display=True, effect=DEFAULT_EFFECT)
        self._worker_factory = worker_factory or (lambda e, c, r: EngineWorker(e, c, r))
        self._thread: QThread | None = None
        self._worker: EngineWorker | None = None
        self._last: DemoFrame | None = None
        self._updating = False  # suppress signals while filling widgets programmatically

        self._build_ui()
        self._build_shortcuts()
        self._fill_from_config()
        if autostart:
            self.start()

    # ================================================================ UI
    def _build_ui(self) -> None:
        self.video = ImageView("Camera stopped — press Start (Space)", (640, 360))
        self.cutout_view = ImageView("Cut-out", (240, 160))
        self.perspective_view = ImageView("Perspective", (240, 160))
        previews = QHBoxLayout()
        for title, view in (("Cut-out (transparent = checkerboard)", self.cutout_view),
                            ("Perspective (flattened)", self.perspective_view)):
            box = QGroupBox(title)
            lay = QVBoxLayout(box)
            lay.addWidget(view)
            previews.addWidget(box)
        left = QVBoxLayout()
        left.addWidget(self.video, stretch=3)
        left.addLayout(previews, stretch=1)

        panel = QWidget()
        side = QVBoxLayout(panel)
        side.addWidget(self._effect_group())
        side.addWidget(self._camera_group())
        side.addWidget(self._fingertip_group())
        side.addWidget(self._smoothing_group())
        side.addWidget(self._selection_group())
        side.addWidget(self._display_group())
        self.message = QLabel("")
        self.message.setWordWrap(True)
        side.addWidget(self.message)
        side.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)

        central = QWidget()
        root = QHBoxLayout(central)
        root.addLayout(left, stretch=1)
        root.addWidget(scroll)
        self.setCentralWidget(central)

        self.state_label = QLabel("Stopped")
        self.perf_label = QLabel("")
        self.statusBar().addWidget(self.state_label, 1)
        self.statusBar().addPermanentWidget(self.perf_label)

    def _effect_group(self) -> QGroupBox:
        box = QGroupBox("Effect inside the quadrilateral")
        lay = QVBoxLayout(box)
        self.effect_combo = QComboBox()
        for name in effect_names():
            self.effect_combo.addItem(effect_label(name), name)
        self.effect_combo.currentIndexChanged.connect(
            lambda _i: self._render_changed("effect", self.effect_combo.currentData()))
        lay.addWidget(self.effect_combo)
        note = QLabel("E / Shift+E: next / previous effect.  0: off")
        note.setStyleSheet("color:#888;")
        lay.addWidget(note)
        return box

    def step_effect(self, step: int) -> None:
        count = self.effect_combo.count()
        self.effect_combo.setCurrentIndex((self.effect_combo.currentIndex() + step) % count)

    def _camera_group(self) -> QGroupBox:
        box = QGroupBox("Camera")
        form = QFormLayout(box)
        self.camera_combo = QComboBox()
        self.camera_combo.addItem(f"Camera {self._camera_config.index}", self._camera_config.index)
        self.find_button = QPushButton("Find cameras")
        self.find_button.clicked.connect(self._find_cameras)
        self.resolution_combo = QComboBox()
        for w, h in RESOLUTIONS:
            self.resolution_combo.addItem(f"{w} x {h}", (w, h))
        self.camera_combo.currentIndexChanged.connect(self._camera_changed)
        self.resolution_combo.currentIndexChanged.connect(self._camera_changed)
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self.toggle_running)
        self.reset_button = QPushButton("Reset tracking")
        self.reset_button.clicked.connect(self.reset_tracking)
        form.addRow("Device", self.camera_combo)
        form.addRow("", self.find_button)
        form.addRow("Resolution", self.resolution_combo)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.reset_button)
        form.addRow(buttons)
        return box

    def _fingertip_group(self) -> QGroupBox:
        box = QGroupBox("Quadrilateral fingertips")
        form = QFormLayout(box)
        self.quad_enabled = QCheckBox("Build quadrilateral")
        self.preset_combo = QComboBox()
        self.preset_combo.addItems([*PRESETS, "Custom"])
        self.preset_combo.currentTextChanged.connect(self._preset_chosen)
        self.corner_combos = []
        form.addRow(self.quad_enabled)
        form.addRow("Preset", self.preset_combo)
        for i in range(4):
            combo = QComboBox()
            for fid in FingertipId:
                combo.addItem(tip_name(fid), fid)
            combo.currentIndexChanged.connect(self._quad_changed)
            self.corner_combos.append(combo)
            form.addRow(f"Point {i + 1}", combo)
        self.allow_non_convex = QCheckBox("Allow non-convex")
        self.allow_out_of_bounds = QCheckBox("Allow points outside the frame")
        self.min_area = QSpinBox()
        self.min_area.setRange(0, 1_000_000)
        self.min_area.setSingleStep(100)
        self.min_area.setSuffix(" px²")
        for w in (self.quad_enabled, self.allow_non_convex, self.allow_out_of_bounds):
            w.toggled.connect(self._quad_changed)
        self.min_area.valueChanged.connect(self._quad_changed)
        form.addRow(self.allow_non_convex)
        form.addRow(self.allow_out_of_bounds)
        form.addRow("Minimum area", self.min_area)
        return box

    def _smoothing_group(self) -> QGroupBox:
        box = QGroupBox("Smoothing")
        form = QFormLayout(box)
        self.smooth_method = QComboBox()
        self.smooth_method.addItem("One Euro (adaptive)", "one_euro")
        self.smooth_method.addItem("Exponential (EMA)", "ema")
        self.smooth_method.addItem("Off", "none")
        self.min_cutoff = QDoubleSpinBox()
        self.min_cutoff.setRange(0.01, 20.0)
        self.min_cutoff.setSingleStep(0.1)
        self.min_cutoff.setToolTip("Lower = steadier when still, more lag")
        self.beta = QDoubleSpinBox()
        self.beta.setRange(0.0, 500.0)
        self.beta.setSingleStep(5.0)
        self.beta.setToolTip("Higher = less lag when moving fast")
        self.hold_frames = QSpinBox()
        self.hold_frames.setRange(0, 60)
        self.hold_frames.setToolTip("Frames a hand is kept after it disappears")
        self.smooth_method.currentIndexChanged.connect(self._smoothing_changed)
        for w in (self.min_cutoff, self.beta):
            w.valueChanged.connect(self._smoothing_changed)
        self.hold_frames.valueChanged.connect(self._smoothing_changed)
        form.addRow("Method", self.smooth_method)
        form.addRow("Min cutoff", self.min_cutoff)
        form.addRow("Beta", self.beta)
        form.addRow("Hold frames", self.hold_frames)
        return box

    def _selection_group(self) -> QGroupBox:
        box = QGroupBox("Selection outputs")
        lay = QVBoxLayout(box)
        self.sel_mask = QCheckBox("Mask")
        self.sel_cutout = QCheckBox("Cut-out (transparent background)")
        self.sel_perspective = QCheckBox("Perspective (flattened)")
        for w in (self.sel_mask, self.sel_cutout, self.sel_perspective):
            w.toggled.connect(self._selection_changed)
            lay.addWidget(w)
        self.save_button = QPushButton("Save outputs (Ctrl+S)")
        self.save_button.clicked.connect(self.save_outputs)
        lay.addWidget(self.save_button)
        note = QLabel(f"Saved to {EXPORT_DIR.relative_to(EXPORT_DIR.parent.parent)}/ (stays on this computer)")
        note.setWordWrap(True)
        note.setStyleSheet("color:#888;")
        lay.addWidget(note)
        return box

    def _display_group(self) -> QGroupBox:
        box = QGroupBox("Display")
        lay = QVBoxLayout(box)
        self.mirror_box = QCheckBox("Mirror view (selfie)")
        self.mirror_box.toggled.connect(lambda on: self._render_changed("mirror_display", on))
        lay.addWidget(self.mirror_box)
        self.layer_boxes = {}
        for field, label in RENDER_LAYERS:
            check = QCheckBox(label)
            check.toggled.connect(lambda on, f=field: self._render_changed(f, on))
            self.layer_boxes[field] = check
            lay.addWidget(check)
        return box

    def _build_shortcuts(self) -> None:
        bindings = [
            ("Space", self.toggle_running), ("R", self.reset_tracking), ("Ctrl+S", self.save_outputs),
            ("M", self.mirror_box.toggle), ("Ctrl+Q", self.close),
            ("E", lambda: self.step_effect(1)), ("Shift+E", lambda: self.step_effect(-1)),
            ("0", lambda: self.effect_combo.setCurrentIndex(0)),
        ]
        for i, name in enumerate(PRESETS):
            bindings.append((str(i + 1), lambda n=name: self.preset_combo.setCurrentText(n)))
        self._shortcuts = []
        for keys, handler in bindings:
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(handler)
            self._shortcuts.append(shortcut)

    def _fill_from_config(self) -> None:
        self._updating = True
        q, s, sel, r = (self._engine_config.quadrilateral, self._engine_config.smoothing,
                        self._engine_config.selection, self._render_config)
        self.quad_enabled.setChecked(q.enabled)
        for combo, fid in zip(self.corner_combos, q.fingertips):
            combo.setCurrentIndex(combo.findData(fid))
        preset = next((n for n, tips in PRESETS.items() if tips == q.fingertips), "Custom")
        self.preset_combo.setCurrentText(preset)
        self.allow_non_convex.setChecked(q.allow_non_convex)
        self.allow_out_of_bounds.setChecked(q.allow_out_of_bounds)
        self.min_area.setValue(int(q.min_area_px))
        self.smooth_method.setCurrentIndex(self.smooth_method.findData(s.method))
        self.min_cutoff.setValue(s.min_cutoff)
        self.beta.setValue(s.beta)
        self.hold_frames.setValue(s.hold_frames)
        self.sel_mask.setChecked(sel.mask)
        self.sel_cutout.setChecked(sel.extract_region)
        self.sel_perspective.setChecked(sel.perspective)
        self.mirror_box.setChecked(r.mirror_display)
        self.effect_combo.setCurrentIndex(self.effect_combo.findData(r.effect))
        for field, check in self.layer_boxes.items():
            check.setChecked(getattr(r, field))
        res_index = self.resolution_combo.findData((self._camera_config.width, self._camera_config.height))
        if res_index >= 0:
            self.resolution_combo.setCurrentIndex(res_index)
        self._updating = False

    # ================================================================ control changes
    def _show_message(self, text: str, error: bool = False) -> None:
        self.message.setText(text)
        self.message.setStyleSheet("color:#e05050;" if error else "color:#4a4;")

    @Slot(str)
    def _preset_chosen(self, name: str) -> None:
        if self._updating or name not in PRESETS:
            return
        self._updating = True
        for combo, fid in zip(self.corner_combos, PRESETS[name]):
            combo.setCurrentIndex(combo.findData(fid))
        self._updating = False
        self._quad_changed()

    def _quad_changed(self, *_args) -> None:
        if self._updating:
            return
        tips = tuple(c.currentData() for c in self.corner_combos)
        preset = next((n for n, t in PRESETS.items() if t == tips), "Custom")
        if self.preset_combo.currentText() != preset:
            self._updating = True
            self.preset_combo.setCurrentText(preset)
            self._updating = False
        try:
            quad = QuadrilateralConfig(
                enabled=self.quad_enabled.isChecked(), fingertips=tips,
                min_area_px=float(self.min_area.value()),
                allow_non_convex=self.allow_non_convex.isChecked(),
                allow_out_of_bounds=self.allow_out_of_bounds.isChecked(),
                min_area_fraction=self._engine_config.quadrilateral.min_area_fraction,
                min_vertex_distance_px=self._engine_config.quadrilateral.min_vertex_distance_px,
                collinear_tolerance_px=self._engine_config.quadrilateral.collinear_tolerance_px,
            )
        except ConfigurationError as exc:
            self._show_message(f"Not applied: {exc}", error=True)
            return
        self._show_message("")
        self._apply(quadrilateral=quad)

    def _smoothing_changed(self, *_args) -> None:
        if self._updating:
            return
        method = self.smooth_method.currentData()
        for w in (self.min_cutoff, self.beta):
            w.setEnabled(method == "one_euro")
        try:
            smoothing = dataclasses.replace(
                self._engine_config.smoothing, method=method, min_cutoff=self.min_cutoff.value(),
                beta=self.beta.value(), hold_frames=self.hold_frames.value())
        except ConfigurationError as exc:
            self._show_message(f"Not applied: {exc}", error=True)
            return
        self._apply(smoothing=smoothing)

    def _selection_changed(self, *_args) -> None:
        if self._updating:
            return
        selection = dataclasses.replace(
            self._engine_config.selection, mask=self.sel_mask.isChecked(),
            extract_region=self.sel_cutout.isChecked(), perspective=self.sel_perspective.isChecked())
        self._apply(selection=selection)

    def _apply(self, **changes) -> None:
        self._engine_config = dataclasses.replace(self._engine_config, **changes)
        if self._worker is not None:
            self._worker.request_config(**changes)

    def _render_changed(self, field: str, value: bool) -> None:
        if self._updating:
            return
        self._render_config = dataclasses.replace(self._render_config, **{field: value})
        if self._worker is not None:
            self._worker.request_render(**{field: value})

    def _camera_changed(self, *_args) -> None:
        if self._updating:
            return
        w, h = self.resolution_combo.currentData()
        index = self.camera_combo.currentData()
        self._camera_config = dataclasses.replace(self._camera_config, index=index, width=w, height=h)
        if self._worker is not None:
            self._worker.request_camera(self._camera_config)

    def _find_cameras(self) -> None:
        running = self._worker is not None
        if running:
            self.stop()  # probing opens devices; avoid fighting the running camera
        self._show_message("Looking for cameras (a few seconds)...")
        self.repaint()
        cameras = list_cameras()
        self._updating = True
        self.camera_combo.clear()
        for cam in cameras:
            self.camera_combo.addItem(f"Camera {cam.index} ({cam.width}x{cam.height} default)", cam.index)
        if not cameras:
            self.camera_combo.addItem(f"Camera {self._camera_config.index}", self._camera_config.index)
        idx = self.camera_combo.findData(self._camera_config.index)
        self.camera_combo.setCurrentIndex(max(idx, 0))
        self._updating = False
        self._show_message(f"Found {len(cameras)} camera(s).", error=not cameras)
        if running:
            self.start()

    # ================================================================ running
    def toggle_running(self) -> None:
        if self._worker is None:
            self.start()
        else:
            self.stop()

    def start(self) -> None:
        if self._worker is not None:
            return
        self._worker = self._worker_factory(self._engine_config, self._camera_config, self._render_config)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.error.connect(self._on_error)
        self._worker.info.connect(self._on_info)
        self._worker.running_changed.connect(self._on_running_changed)
        self._thread.start()
        self.start_button.setText("Stop")
        self.state_label.setText("Starting camera and model...")

    def stop(self) -> None:
        worker, thread = self._worker, self._thread
        if worker is None:
            return
        worker.stop()
        if thread is not None:
            thread.quit()
            if not thread.wait(5000):
                self._show_message("The camera thread did not stop within 5 s.", error=True)
            thread.deleteLater()
        self._worker = self._thread = None
        self.start_button.setText("Start")
        self.state_label.setText("Stopped")

    def reset_tracking(self) -> None:
        if self._worker is not None:
            self._worker.request_reset()
            self._show_message("Tracking reset.")

    @Slot(bool)
    def _on_running_changed(self, running: bool) -> None:
        if not running and self._worker is not None:
            # worker ended on its own (error or camera gone): clean up the thread
            self.stop()

    @Slot(str)
    def _on_error(self, text: str) -> None:
        self._show_message(text, error=True)
        self.state_label.setText(text)

    @Slot(str)
    def _on_info(self, text: str) -> None:
        self._show_message(text)

    @Slot(object)
    def _on_frame(self, frame: DemoFrame) -> None:
        self._last = frame
        self.video.set_image(frame.picture)
        result = frame.result
        selection = result.selection
        mirror = self._render_config.mirror_display
        cut = per = None
        if selection is not None and selection.region_bgra is not None and selection.region_bgra.size:
            img = checkerboard(selection.region_bgra)
            cut = to_qimage(cv2.flip(img, 1) if mirror else img)
        if selection is not None and selection.warped is not None:
            per = to_qimage(cv2.flip(selection.warped, 1) if mirror else selection.warped)
        self.cutout_view.set_image(cut)
        self.perspective_view.set_image(per)
        self.state_label.setText(f"{result.status.state.name}: {result.status.message}")
        t = result.timings
        fps = f"{t.fps:.1f}" if t.fps else "-"
        cam = f"{frame.camera_fps:.1f}" if frame.camera_fps else "-"
        self.perf_label.setText(
            f"engine {fps} FPS | camera {cam} FPS | total {t.total_ms:.1f} ms | detection {t.detection_ms:.1f} ms"
            f" | {result.frame_size[0]}x{result.frame_size[1]}")
        if self._worker is not None:
            self._worker.frame_consumed()

    # ================================================================ saving / closing
    def save_outputs(self) -> Path | None:
        frame = self._last
        if frame is None:
            self._show_message("Nothing to save yet.", error=True)
            return None
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        saved = []
        frame.picture.save(str(EXPORT_DIR / f"{stamp}_view.png"))
        saved.append("view")
        selection = frame.result.selection
        if selection is not None:
            if selection.mask is not None:
                cv2.imwrite(str(EXPORT_DIR / f"{stamp}_mask.png"), selection.mask)
                saved.append("mask")
            if selection.region_bgra is not None and selection.region_bgra.size:
                cv2.imwrite(str(EXPORT_DIR / f"{stamp}_cutout.png"), selection.region_bgra)
                saved.append("cut-out")
            if selection.warped is not None:
                cv2.imwrite(str(EXPORT_DIR / f"{stamp}_perspective.png"), selection.warped)
                saved.append("perspective")
        self._show_message(f"Saved {', '.join(saved)} as {stamp}_*.png in data/exports/")
        return EXPORT_DIR

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.stop()
        super().closeEvent(event)
