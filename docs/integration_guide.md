# Integration guide

How to use the `hand_tracking` engine inside another Python project. For every class and
function see the generated [API reference](api_reference.md); for the design see
[architecture.md](architecture.md).

## 1. What you get

For each video frame you pass in, one `FrameResult` with:

- both hands (`left_hand`, `right_hand`): 21 named landmarks each, in pixels and as
  fractions of the frame (`normalized`), plus a relative depth `z`;
- all 10 fingertips, always present, each marked valid or not;
- a quadrilateral built from four fingertips you choose (default: both thumbs and both
  index fingers), ordered and validated, with the reason when it is not usable;
- optionally a mask, a transparent cut-out and a perspective-corrected ("flattened")
  image of the selected area;
- a tracking state (`NO_HANDS`, `QUADRILATERAL_VALID`, …) and per-stage timings.

`LEFT` always means the person's real left hand. Nothing is generated or stylised: all
outputs are pixels of your input frame.

## 2. Install into your project

Requirements: Python 3.10 or newer (as declared in `pyproject.toml`) and MediaPipe 1.4. At the
time of writing MediaPipe has no build for Python 3.15. Developed and tested on macOS 26 with Python 3.14 only.

```bash
# inside your project's virtual environment
python -m pip install "/path/to/AI hand tracking"           # or: pip install -e for development
python -m pip install "/path/to/AI hand tracking[demo]"     # only if you also want PySide6 for the demo
```

Then download the hand model (7.8 MB, checked against its SHA-256):

```bash
python -m hand_tracking.model_download            # saves ./models/hand_landmarker.task
python -m hand_tracking.model_download --output /any/path/hand_landmarker.task
```

The engine looks for the model in this order: `DetectionConfig(model_path=...)`, the
environment variable `HAND_TRACKING_MODEL`, `./models/hand_landmarker.task` in the current
folder, and (only inside this project's own folder) its `models/`. If nothing is found,
`ModelNotFoundError` lists every place it tried.

On macOS the app that runs Python (Terminal, an IDE) needs camera permission:
System Settings → Privacy & Security → Camera.

## 3. Quick start: webcam

```python
from hand_tracking import CameraConfig, CameraManager, HandTrackingEngine

with HandTrackingEngine() as engine, CameraManager(CameraConfig(index=0)) as camera:
    for frame, result in engine.stream(camera):
        if result.left_hand is not None:
            print("left index fingertip at", result.left_hand.index_tip.pixel)
        if result.frame_index >= 300:
            break
```

`engine.stream` reads, processes and yields `(frame, result)` until you `break`. Camera
errors (for example `CameraDisconnectedError`) are raised to you.

## 4. Frames from your own source

Any `uint8` image of shape `(height, width, 3)` works: video files, screen captures, frames
from another library. Call `process_frame` yourself:

```python
from hand_tracking import EngineConfig, HandTrackingEngine

engine = HandTrackingEngine(EngineConfig(color_order="bgr"))  # "rgb" if your frames are RGB
engine.start()
try:
    for time_ms, frame in my_frames():                 # your own loop
        result = engine.process_frame(frame, time_ms)  # time in ms; None = use the clock
finally:
    engine.stop()
```

- **Timestamps.** Pass the frame's own time (for a video: `frame_number * 1000 / fps`) so
  smoothing works the same at any processing speed. Values that do not increase are bumped.
- **Mirrored frames.** If your frames are already flipped like a selfie, set
  `EngineConfig(input_is_mirrored=True)` so left and right stay correct. Coordinates always
  refer to the frame exactly as you passed it.
- **Frame size** may change between frames; tracking restarts when it does.
- **The input frame is never modified.** Every output is a new, read-only array.
- `examples/02_process_video_file.py` is a complete video-file-to-CSV program.

## 5. Reading the result

```python
from hand_tracking import FingertipId, HandSide, TrackingState

tip = result.fingertip(FingertipId.RIGHT_INDEX)
if tip.valid:                       # LOST fingertips have no coordinates (None)
    x, y = tip.pixel                # pixels, origin top-left, may lie slightly outside the frame
    u, v = tip.normalized           # fractions of width/height
    print(tip.status.name, tip.in_frame)   # FRESH this frame, or HELD (briefly kept after a miss)

hand = result.hand(HandSide.LEFT)   # or result.left_hand
if hand is not None:
    wrist = hand.wrist.pixel
    x0, y0, w, h = hand.bounding_box

if result.status.state is TrackingState.QUADRILATERAL_VALID:
    ...
```

Headline states, highest priority first: `INITIALIZING`, `TRACKING_LOST`,
`QUADRILATERAL_VALID`, `QUADRILATERAL_INVALID`, `FINGERTIPS_AVAILABLE`,
`BOTH_HANDS_DETECTED`, `ONE_HAND_DETECTED`, `NO_HANDS`. For details use the flags on
`result.status` (`left_available`, `fingertips_available`, `quadrilateral_valid`,
`message`, …).

`z` is relative depth (smaller = closer), not centimetres. Coordinates are smoothed;
`EngineConfig(keep_raw=True)` also returns the unsmoothed hands.

## 6. Quadrilateral and selection

```python
from hand_tracking import EngineConfig, FingertipId as F, QuadrilateralConfig, SelectionConfig

config = EngineConfig(
    quadrilateral=QuadrilateralConfig(
        fingertips=(F.LEFT_THUMB, F.LEFT_MIDDLE, F.RIGHT_THUMB, F.RIGHT_MIDDLE),  # any 4 different
        min_area_px=400.0,           # reject tiny shapes
        allow_non_convex=False,      # reject "dented" shapes
        allow_out_of_bounds=False,   # reject corners outside the frame
    ),
    selection=SelectionConfig(mask=True, extract_region=True, perspective=True),  # all off by default
)
```

- The four points are put in order automatically (clockwise on screen from the corner
  nearest the top-left), so crossed hands still give a proper outline.
- When invalid, `result.quadrilateral.issues` lists every problem (`MISSING_POINTS`,
  `DUPLICATE_POINTS`, `COLLINEAR`, `SELF_INTERSECTING`, `NON_CONVEX`, `TOO_SMALL`,
  `OUT_OF_BOUNDS`) and `.message` gives readable text. It is never an exception.
- `result.selection` is `None` unless the quadrilateral is valid and an output is enabled:
  - `mask`: full-frame `uint8`, 255 inside; `mask[y, x]` matches `frame[y, x]`.
  - `region_bgra`: the bounding box `selection.bounding_rect` as BGRA (RGBA for RGB input),
    transparent outside the quadrilateral. Save it as PNG to keep transparency.
  - `warped`: the area flattened to an upright rectangle; size from the edge lengths or
    `SelectionConfig(perspective_size=(w, h))`. `warp_matrix` maps frame → flattened points.
    The proportions are estimated (no camera calibration), so set `perspective_size` when
    you know the real shape, e.g. an A4 page.

Without hands or a camera, the same functions work on any four points:

```python
from hand_tracking import build_quadrilateral, extract_region, warp_to_rectangle

quad = build_quadrilateral([(560, 470), (250, 120), (200, 420), (600, 170)], frame_size=(800, 600))
if quad.valid:
    cutout, (x, y, w, h) = extract_region(image, quad.vertices)
    flat, matrix = warp_to_rectangle(image, quad.vertices)
```

## 7. Changing settings while running

```python
import dataclasses

engine.update_config(quadrilateral=dataclasses.replace(engine.config.quadrilateral, fingertips=new_tips))
engine.update_config(selection=SelectionConfig(extract_region=True))
engine.update_config(smoothing=SmoothingConfig(min_cutoff=1.0, beta=20.0))
engine.restart(detection=DetectionConfig(num_hands=1))   # detection settings reload the model
engine.reset()                                           # forget tracked hands (e.g. new video)
```

Changes apply from the next frame. All configs are frozen and validated: invalid values
raise `ConfigurationError` immediately.

## 8. Threads and GUIs

One engine belongs to one thread: MediaPipe needs frames in time order. A second thread
calling `process_frame` during a call gets a `HandTrackingError`. In a GUI, run camera +
engine in a worker thread and send results to the GUI, as `demo/worker.py` does with
PySide6 (a request queue for settings, and frames dropped for display, never for tracking,
when the GUI is slow).

## 9. Drawing

```python
from hand_tracking import RenderConfig, Renderer

renderer = Renderer(RenderConfig(mirror_display=True, fingertip_labels=True))
picture = renderer.render(frame, result)   # new image; frame unchanged
```

Every layer can be switched off. Drawing is never needed for tracking.

## 10. Performance (measured on an Apple M5, 1280x720)

| Stage | Median |
|---|---|
| Hand detection, 4 CPU threads (default) | 7.2 ms with two hands |
| Landmarks, smoothing, fingertips, quadrilateral | about 0.6 ms |
| Mask + cut-out + perspective (when enabled) | about 0.7–0.9 ms |
| **Whole engine** | **about 8.6 ms** — a 30 FPS camera allows 33 ms |

Tips: leave selection outputs off when you do not need them; resolution hardly changes
detection time; the GPU delegate (`DetectionConfig(delegate="gpu")`) works on macOS but was
slower than the CPU here. `scripts/benchmark.py` measures your own machine.

## 11. Errors

| Exception | When |
|---|---|
| `ModelNotFoundError` | model file not found (message lists where it looked) |
| `ConfigurationError` | invalid setting |
| `InvalidFrameError` | not a `uint8` `(H, W, 3)` array, or empty |
| `EngineNotStartedError` | `process_frame` before `start()` / outside `with` |
| `CameraOpenError`, `CameraDisconnectedError` | camera problems (`CameraManager.reconnect()` exists) |

All derive from `HandTrackingError`.

## 12. Troubleshooting

- **"Hand landmark model not found"** — run `python -m hand_tracking.model_download`, or
  pass `DetectionConfig(model_path=...)`, or set `HAND_TRACKING_MODEL`.
- **Camera does not open** — give the app camera permission (section 2); close other apps
  using the camera; try another `CameraConfig(index=...)` (`list_cameras()` probes them).
- **Left and right are swapped** — your frames are mirrored: set `input_is_mirrored=True`.
- **Hands lost often** — keep both hands fully in view; raise `SmoothingConfig.hold_frames`
  to bridge short gaps.
- **Log line "Using NORM_RECT without IMAGE_DIMENSIONS"** — printed by MediaPipe; measured
  in Phase 7 to change landmarks by a median of 0.1 px. Safe to ignore.

## 13. Known limitations

- Left/right comes from MediaPipe's handedness model; with wrists fully crossed it can be
  wrong.
- `z` is relative, not metric. No camera calibration is used.
- Real camera unplug/reconnect was only tested with a simulated camera.
- Tested on macOS (Apple M5) with Python 3.14 only.
