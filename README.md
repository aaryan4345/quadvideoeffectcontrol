# Hand Tracking & Quadrilateral Selection Engine

A reusable Python engine for real-time two-hand tracking, 10-fingertip detection and
fingertip-defined image selection.

- Tracks both hands from a webcam (or any frames you supply): 21 landmarks per hand, with a
  stable LEFT/RIGHT identity (the person's real hands), smoothing and brief-loss handling.
- Gives all 10 fingertips in pixels and normalized coordinates, each marked valid or not.
- Builds a quadrilateral from any four fingertips you choose (default: both thumbs and both
  index fingers), puts the corners in order, and rejects unusable shapes with a reason.
- Optionally produces a selection mask, a transparent cut-out and a perspective-corrected
  ("flattened") image of the selected area. The input frame is never modified.
- Reports a tracking state and per-stage timings; about **8.6 ms per 1280x720 frame** with
  two hands on an Apple M5 (measured).

No generative AI, filters or stylisation: every output consists of pixels of the input frame.

## Setup (this repository, macOS, Python 3.14)

```bash
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e ".[demo,dev]"
.venv/bin/python -m hand_tracking.model_download
```

The last command downloads the 7.8 MB MediaPipe hand model into `models/` and checks its
SHA-256. On macOS, allow camera access for Terminal (System Settings → Privacy & Security →
Camera).

## Try it

Run these from the project folder (`cd` into it first):

```bash
.venv/bin/python demo/main.py                          # the demo window
.venv/bin/python examples/01_fingertips_from_webcam.py # fingertip coordinates
.venv/bin/python examples/04_geometry_only.py          # no camera needed
```

In the demo window, whatever is inside the quadrilateral is shown with a live video
effect (cartoon, black & white, pencil sketch, thermal, pixelate, ...). Pick one in the
**Effect inside the quadrilateral** box, or press `E` / `Shift+E` to step through them and
`0` to turn it off. In your own code: `RenderConfig(effect="cartoon")`, or
`apply_effect(image, "pencil")` on any image.

## Use it in your own code

```python
from hand_tracking import CameraConfig, CameraManager, EngineConfig, HandTrackingEngine, SelectionConfig

config = EngineConfig(selection=SelectionConfig(extract_region=True, perspective=True))
with HandTrackingEngine(config) as engine, CameraManager(CameraConfig()) as camera:
    for frame, result in engine.stream(camera):
        if result.left_hand is not None:
            print(result.left_hand.index_tip.pixel)
        if result.quadrilateral_valid:
            cutout = result.selection.region_bgra    # transparent background
            flat = result.selection.warped           # perspective-corrected
```

Frames from any other source: `engine.process_frame(frame, timestamp_ms)`.
Install into another project with `python -m pip install "/path/to/AI hand tracking"`.

## Documentation

| Document | Contents |
|---|---|
| [docs/integration_guide.md](docs/integration_guide.md) | step-by-step use in another project, settings, errors, troubleshooting |
| [docs/api_reference.md](docs/api_reference.md) | every public class and function (generated from the code) |
| [docs/architecture.md](docs/architecture.md) | design, conventions, measured performance |
| [examples/](examples/) | five runnable scripts |
| [PROJECT_STATE.md](PROJECT_STATE.md) | what was built, decided, tested and verified, phase by phase |

## Examples

| Script | Shows |
|---|---|
| `01_fingertips_from_webcam.py` | minimal loop printing the 10 fingertips |
| `02_process_video_file.py` | frames from a video file → CSV (+ annotated video) |
| `03_cutout_and_perspective.py` | select with your fingers, save cut-out and flattened image |
| `04_geometry_only.py` | quadrilateral, mask, cut-out and perspective on any image, no camera |
| `05_custom_settings.py` | own fingertips, live setting changes, reacting to tracking states |

## Tests and tools

```bash
.venv/bin/python -m pytest                              # unit + integration tests (no webcam needed)
.venv/bin/python -m pytest -m camera                    # tests that use the real webcam
.venv/bin/python scripts/benchmark.py                   # speed on this machine
.venv/bin/python scripts/generate_api_reference.py      # refresh docs/api_reference.md
```

## Project layout

```
src/hand_tracking/   the package: camera, detection, tracking, geometry, selection, visualization, core
demo/                PySide6 demo application (not part of the package)
examples/            five standalone examples
scripts/             checks, benchmark, model download, documentation generator
tests/               pytest suite (fake detector and camera; real model where available)
docs/                architecture, API reference, integration guide
```

## Limitations

Tested on macOS with Python 3.14 only. Left/right can be wrong with wrists fully crossed.
Depth (`z`) is relative, not metric. See the integration guide for details.

## License

MIT — see [LICENSE](LICENSE). The hand model is MediaPipe's HandLandmarker (Apache-2.0),
downloaded separately.
