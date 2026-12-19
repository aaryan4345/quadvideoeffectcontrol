# Project State — Hand Tracking & Quadrilateral Selection Engine

This file is the durable record of the project. It is updated at the end of every phase
so development can continue in a new conversation.

Development follows a strict one-phase-at-a-time protocol: each phase ends with a summary
and stops; the next phase begins only when the user types **CONTINUE**.

## Current phase

**All 14 phases complete.** Phase 14 — Documentation and integration readiness: verified by Claude and run live by the user.

| Phase | Name | Status |
|---|---|---|
| 1 | Requirements and hardware assessment | Complete |
| 2 | Technology research and selection | Complete |
| 3 | Environment setup | Complete |
| 4 | Architecture design | Complete |
| 5 | Webcam module | Complete |
| 6 | Hand detection | Complete |
| 7 | Landmark and fingertip tracking | Complete |
| 8 | Tracking stabilization | Complete |
| 9 | Quadrilateral geometry | Complete |
| 10 | Selection and perspective transformation | Complete |
| 11 | Reusable engine integration | Complete |
| 12 | Demonstration application | Complete |
| 13 | Testing and optimization | Complete |
| 14 | Documentation and integration readiness | Complete |

## Hardware and environment (detected 2026-12-16, read-only checks)

| Item | Value |
|---|---|
| OS | macOS 26.5.2 (build 25F84), arm64 |
| CPU / GPU | Apple M5, 10 cores, Metal 4 (integrated GPU) |
| RAM | 16 GB unified memory (no separate GPU memory) |
| Camera | Built-in "MacBook Pro Camera" (only camera detected; OpenCV index 0, 1280×720 at ~29 FPS verified) |
| Python installed | 3.15.2 (default `python3`), 3.14.8 (python.org framework builds), 3.9.6 (Apple system) |
| Tooling | No Homebrew, conda, pyenv or uv installed |
| Repository | `AI hand tracking/` (renamed from `AI hand tracking ` — trailing space removed), branch `main`, no remote, MIT License |

## User profile and answers (Phase 1)

| Question | Answer / decision |
|---|---|
| Python experience | Beginner — explain steps and commands fully |
| Development environment | Left to the engineer — plan: macOS Terminal + project virtual environment |
| Install a separate Python if needed | Approved |
| Camera | Left to the engineer — plan: built-in camera, 1280×720 default, configurable |
| Project location | This repository folder only |
| Git | Commit at the end of each phase |
| Demo interface | Left to the engineer — to be decided in Phase 2 |
| Future consumer application | Unknown — keep the API framework-neutral |
| Usage conditions | Short distance from camera, normal conditions |
| License | Engineer's choice — existing MIT License kept; dependency licenses checked in Phase 2 |

## Feasibility assessment

- Hardware is well above what real-time two-hand landmark tracking needs; actual FPS will be measured, not estimated.
- **Main risk:** the installed Python versions (3.14, 3.15) may not be supported by MediaPipe. To be verified against PyPI in Phase 2; a supported Python in a virtual environment is approved if needed.
- GPU acceleration for MediaPipe's Python API on macOS is unverified; CPU is expected to be sufficient.
- macOS will ask once for camera permission for the app running Python (Terminal).
- Short-distance use means hands may be partly out of frame; partial visibility must be handled by the tracking state.

## Technologies selected (Phase 2 — approved by user)

Facts below were read from PyPI JSON metadata, the Hugging Face API and the official MediaPipe
docs on 2026-12-16. Nothing has been installed or run yet.

| Role | Choice | Version seen | License | Notes |
|---|---|---|---|---|
| Python | 3.14.8 (already installed, python.org) | — | PSF | MediaPipe 1.4.0 lists 3.9–3.14; 3.15 not listed. No new Python install needed. |
| Hand landmarks | `mediapipe` Tasks `HandLandmarker` | 1.4.0 (2026-12-11), wheel `py3-none-macosx_11_0_arm64` | Apache-2.0 | Use `mp.tasks.vision` API, `RunningMode.VIDEO`, `num_hands=2`. |
| Model | `hand_landmarker.task` (Full, float16) | 7,819,105 bytes, Hugging Face `litert-community/MediaPipe-HandLandmarker-Full` | Apache-2.0 | Downloaded separately in Phase 3. |
| Images / camera / geometry | `opencv-contrib-python` | 5.1.0.95, abi3 arm64 wheel | Apache-2.0 | MediaPipe already depends on the *contrib* package; do not also install `opencv-python` (both provide `cv2`). |
| Arrays | `numpy` | 2.5.5, cp314 arm64 wheel | BSD-3 and others | |
| Demo GUI (optional extra) | `PySide6` (full, user's choice over Essentials-only) | 6.12.1, Python 3.10–3.15 | LGPL-3.0 | Demo only; core never imports it. |
| Tests | `pytest` | 9.2.0 | MIT | Dev extra only. |
| Smoothing | Own One Euro Filter (NumPy) | — | — | Plus EMA and pass-through options. |
| Geometry libs | None extra | — | — | NumPy + OpenCV (`fillPoly`, `getPerspectiveTransform`, `warpPerspective`, `boundingRect`). Shapely rejected as unnecessary. |

MediaPipe also pulls in `absl-py`, `flatbuffers`, `sounddevice`, `matplotlib`, `certifi`.

Rejected alternatives: legacy `mediapipe.solutions.hands` (not documented in current docs; status
unverified), Apple Vision hand pose via PyObjC (macOS-only), OpenPose (heavy, restrictive license),
MMPose/RTMPose (PyTorch-sized dependency for no benefit here), Kalman filter (more tuning, little
gain over One Euro for this use), Tkinter (built-in Tk 9.0 is present, but weaker for a multi-pane
live-video UI).

## Environment (Phase 3)

- Virtual environment: `.venv/` created from python.org Python 3.14.8 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`). On-disk size 1.6 GB (full PySide6 also installed PySide6_Pdf and PySide6_WebEngine).
- Packages installed with pip; direct pins in `requirements.txt`, full freeze in `requirements-lock.txt`.
- Model: `models/hand_landmarker.task`, 7,819,105 bytes, SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`, from
  `https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task`. Not committed (`.gitignore`).
- The system python.org Python lacks root certificates (urllib SSL error); pip is unaffected. Fix if ever needed: run `Install Certificates.command` in Applications → Python 3.14.

## Architecture decisions

Approved by user in `docs/architecture.md`. Key points:
- `src/` layout package `hand_tracking`; only `detection/hand_detector.py` imports MediaPipe; no package module imports PySide6.
- Additions to the suggested structure: `core/coordinates.py`, `core/timing.py`, `core/exceptions.py`, `demo/worker.py`, `scripts/download_model.py`, `tests/fakes.py`.
- MediaPipe Tasks `HandLandmarker` in VIDEO mode, synchronous `process_frame(frame, timestamp_ms)`; input BGR by default, never modified.
- `LEFT` always means the user's real left hand; engine processes un-mirrored frames, `input_is_mirrored` flag for mirrored input; display mirroring only in the renderer.
- Immutable result dataclasses: `FrameResult`, `Hand`, `Landmark`, `Fingertip` (`FRESH`/`HELD`/`LOST`), `Quadrilateral` (ordered vertices + `issues`), `Selection`, `TrackingStatus`, `Timings`.
- Hold window (3 frames and 150 ms) then `LOST` with `None` coordinates; filters reset.
- One Euro filter default, EMA and none selectable.
- Quad vertices ordered by angle around centroid, clockwise from top-left; validation for missing, duplicate, collinear, self-intersecting, non-convex, too small, out of bounds.
- Mask / extraction / perspective off by default; rendering outside `process_frame`.
- Model file downloaded, not committed.
- Phase 5 camera decisions: `CameraConfig` lives in `core/configuration.py`; `CameraManager` accepts an injectable `capture_factory` (used by tests); `open()` waits for a first valid frame and hands it to the first `read()`; `read()` retries up to `max_consecutive_failures` then raises `CameraDisconnectedError` and closes; timestamps strictly increase, also across `reconnect()`; `actual_resolution` comes from real frames, not camera properties; AVFoundation backend on macOS by default; cameras identified by index (no names via OpenCV on macOS).
- Phase 6 detection decisions: `MediaPipeHandDetector` (only MediaPipe importer) returns `RawDetection(label, score, landmarks (21,3) float32, world_landmarks, visibility, presence)`; labels passed through unchanged (mirroring correction is the landmark processor's job, Phase 7); highest-scoring handedness category used; timestamps forced strictly increasing; frame validated (`InvalidFrameError`) and never modified (BGR→RGB makes a new buffer); model found via `DetectionConfig.model_path`, `$HAND_TRACKING_MODEL`, `./models/`, then `<project>/models/`; detection names in `hand_tracking/__init__.py` are lazy so `import hand_tracking` does not load MediaPipe (measured 78 ms vs ~510 ms).
- Phase 7 decisions: `Hand` stores its 5 `Fingertip`s, `frame_size` and `raw_label`; `Fingertip` gained `in_frame`; result arrays (`world_landmarks`) are copied and read-only; points outside the image are kept and flagged, bounding boxes clipped; `LandmarkProcessor.assign()` keeps the higher-scoring hand when two share a label and reports the other in `unassigned` (tracker resolves in Phase 8); fingertip confidence = hand handedness score; `select_points()` bridges fingertips to geometry.
- Phase 8 decisions: One Euro filter (default; Casiez et al., CHI 2012) on normalized x, y, z per landmark, EMA and pass-through selectable; Kalman not used. Defaults tuned from recorded data to `min_cutoff=0.5`, `beta=40` (design's 0.02 assumed pixel units; first guess 5.0 lagged too much). Tracker trusts distinct labels; repairs duplicate labels by wrist continuity (or score with no history); a single hand whose label flips near the other side's last position keeps its old side until the flip lasts `handedness_switch_frames`; HELD for ≤ `hold_frames` and ≤ `hold_ms`, then LOST (None, filter reset); `recently_lost` drives TRACKING_LOST for `lost_display_ms`; wrist jump > `jump_reset_distance` restarts the filter. `TrackingStatus.all_landmarks_available` = every landmark of every available hand inside the frame. Headline state priority as in `tracking_state.py`.
- Phase 14 decisions: model download moved into the package (`python -m hand_tracking.model_download`) because scripts are not installed with the package; outside the source checkout the default model location is `./models/` and the lookup no longer points into site-packages; API reference generated from the code (cannot describe non-existent API; a test fails if it is stale); examples write to git-ignored `data/examples/`; guide snippets were executed against fake hands to verify every name.
- Phase 13 decisions: optimize only measured hot spots and prove outputs unchanged (pixel-for-pixel against the previous implementation and a brute-force reference); GPU delegate kept as an option but not recommended on this Mac (not faster, slower at high resolution); default CPU thread count changed to 4 (or the core count if smaller) after the with-hands benchmark; `cpu_num_threads=None` still gives MediaPipe's own default; benchmark preview window drawn outside the timed engine call; no timing assertions in tests (would be flaky); `coverage` not installed, so the gap review was done by listing public code never referenced in tests.
- Phase 12 decisions: renderer is part of the package (optional, never draws on the input) with its own `RenderConfig`; the demo uses only the public API through a QThread worker with a request queue (engine used from one thread only); display back-pressure drops display frames, never tracking frames; errors shown in the window, never crash it; previews mirrored like the main view (lesson from Phase 10); exports go to git-ignored `data/exports/`; GUI tests run with Qt's offscreen platform.
- Phase 11 decisions: engine lives in `core/engine.py` and only wires existing parts; detector injectable (protocol) and MediaPipe loaded only in `start()`; live `update_config` for smoothing/quadrilateral/selection, `restart(detection=...)` for detection; concurrent `process_frame` refused with `HandTrackingError`; non-increasing timestamps bumped; tracker reset on frame-size change; selection stages timed separately; `fps` = processing rate (wall clock, 30 frames); `stream()` opens but never closes the caller's camera; renderer deferred to Phase 12 with the demo.
- Phase 10 decisions: mask uses an exact pixel-centre rule (own NumPy scanline fill) instead of `cv2.fillPoly`, which was measured to over-fill edges (40,401 px for a 200x200 square); cut-out is BGRA of the clipped bounding rect, alpha 255/0 and black colour where transparent; perspective maps vertices to TL,TR,BR,BL of an upright rectangle, default size = average opposite edge lengths capped at 2048 px, returns the 3x3 matrix, converts to OpenCV's pixel-centre convention; `make_selection` returns None for an invalid quad or when no output is enabled; all outputs new read-only buffers; selection does not import MediaPipe.
- Phase 9 decisions: geometry takes plain points (`None`/NaN = missing) and never imports tracking; vertex ordering = best of the 3 possible cycles (non-crossing, then largest area), clockwise on screen from the corner nearest top-left (replaces centroid-angle sort — documented in architecture.md); all issues reported, `valid` ignores only issues the config allows (`allow_non_convex`, `allow_out_of_bounds`, both off by default); NON_CONVEX not reported when the shape is already degenerate (duplicate/collinear); `collinear_tolerance_px` (3.0) added; vertices float64 read-only, never moved; `bounding_rect` clipped to the frame when the frame size is known; default fingertips live only in `QuadrilateralConfig`.
- MediaPipe 1.4.0 field names verified: landmarks have `x, y, z, visibility, presence, name`; `Category` has `index, score, display_name, category_name`; `BaseOptions` has `delegate` (DEFAULT/CPU/GPU/NPU) and `cpu_num_threads`; no `HandLandmark` enum.

## Files created / modified

- Phase 1: `PROJECT_STATE.md` (created). Folder renamed to remove trailing space.
- Phase 2: `PROJECT_STATE.md` (updated with technology recommendation).
- Phase 14: `src/hand_tracking/model_download.py`, `scripts/generate_api_reference.py`, `docs/api_reference.md` (generated), `docs/integration_guide.md`, `examples/01..05_*.py`, `tests/test_model_download.py`, `tests/test_docs.py` (created); `README.md`, `scripts/download_model.py` (now a wrapper), `detection/hand_detector.py` (model lookup), `tests/test_detection.py` (modified).
- Phase 13: `scripts/benchmark.py`, `tests/test_utilities.py` (created); `selection/selection_mask.py` (faster fill), `selection/region_extractor.py` (faster cut-out, optional `mask`), `core/engine.py` (passes the mask), `docs/architecture.md` (modified).
- Phase 12: `src/hand_tracking/visualization/{__init__,renderer}.py`, `demo/{__init__,main,interface,worker}.py`, `tests/{conftest,test_renderer,test_demo_worker,test_demo_window}.py` (created); `hand_tracking/__init__.py`, `docs/architecture.md` (modified).
- Phase 11: `src/hand_tracking/core/engine.py`, `core/timing.py`, `tests/test_engine.py`, `scripts/check_engine.py` (created); `core/configuration.py` (`EngineConfig`), `core/models.py` (`Timings`, `FrameResult`), `hand_tracking/__init__.py`, `tests/fakes.py` (`FakeHandDetector`), `docs/architecture.md` (modified).
- Phase 10: `src/hand_tracking/selection/{__init__,selection_mask,region_extractor}.py`, `geometry/perspective_transform.py`, `core/frames.py`, `tests/test_selection.py`, `scripts/check_selection.py` (created); `core/configuration.py` (`SelectionConfig`), `core/models.py` (`Selection`), `detection/hand_detector.py` (`validate_frame` moved to `core/frames.py`, re-exported), `geometry/__init__.py`, `hand_tracking/__init__.py`, `docs/architecture.md` (modified).
- Phase 9: `src/hand_tracking/geometry/{__init__,quadrilateral,polygon_validation}.py`, `tests/test_geometry.py`, `scripts/check_quadrilateral.py` (created); `core/configuration.py` (`QuadrilateralConfig`), `core/models.py` (`QuadIssue`, `Quadrilateral`), `hand_tracking/__init__.py`, `docs/architecture.md` (modified).
- Phase 8 (tuning): `scripts/record_session.py`, `scripts/analyze_smoothing.py` (created); `.gitignore` (`data/`); `core/configuration.py`, `tracking/smoothing.py` (defaults 0.5 / 40); `docs/architecture.md`.
- Phase 8: `src/hand_tracking/tracking/{__init__,smoothing,tracker,tracking_state}.py`, `tests/test_tracking.py`, `scripts/check_tracking.py` (created); `core/configuration.py` (`SmoothingConfig`), `core/models.py` (`TrackingState`, `TrackingStatus`), `hand_tracking/__init__.py`, `docs/architecture.md` (modified).
- Phase 7: `src/hand_tracking/core/{models,coordinates}.py`, `src/hand_tracking/detection/{landmark_processor,fingertip_extractor}.py`, `tests/{__init__,fakes,test_coordinates,test_fingertips}.py`, `scripts/check_fingertips.py` (created); `src/hand_tracking/__init__.py`, `src/hand_tracking/detection/__init__.py` (lazy MediaPipe import), `docs/architecture.md` (data-model updates) (modified).
- Phase 6: `src/hand_tracking/detection/{__init__,hand_detector}.py`, `tests/test_detection.py`, `scripts/download_model.py`, `scripts/check_handedness.py` (created); `src/hand_tracking/core/configuration.py` (added `DetectionConfig`), `src/hand_tracking/__init__.py` (detection exports, lazy-loaded), `.gitignore` (`tests/data/*.jpg`) (modified).
- Phase 5: `pyproject.toml`, `README.md`, `src/hand_tracking/__init__.py`, `src/hand_tracking/core/{__init__,exceptions,configuration}.py`, `src/hand_tracking/camera/{__init__,camera_manager}.py`, `tests/test_camera.py`, `scripts/check_camera_manager.py` (created); `.gitignore` (egg-info/build/dist added).
- Phase 4: `docs/architecture.md` (created).
- Phase 3: `.gitignore`, `requirements.txt`, `requirements-lock.txt`, `scripts/check_environment.py`, `scripts/check_camera.py` (created); `PROJECT_STATE.md` (updated).

## Tests completed

- 2026-12-17 `scripts/check_environment.py` run by Claude: ALL CHECKS PASSED. Confirmed: all five packages import (numpy 2.5.5, OpenCV 5.1.0, MediaPipe 1.4.0, PySide6 6.12.1, pytest 9.2.0); all 15 planned OpenCV functions exist; MediaPipe Tasks `BaseOptions`, `HandLandmarker`, `HandLandmarkerOptions`, `RunningMode` (IMAGE/VIDEO/LIVE_STREAM), `mp.Image`, `mp.ImageFormat` exist; `BaseOptions.Delegate` exists; **legacy `mp.solutions` is absent in 1.4.0**; model loads in VIDEO mode with `num_hands=2`; result has `hand_landmarks`, `hand_world_landmarks`, `handedness`; blank image → 0 hands. Blank-frame timing (no hand, not a benchmark): median 9.2 ms at 1280×720. MediaPipe logs "XNNPACK CPU accelerator".
- 2026-12-17 `scripts/check_camera.py` run by the user in Terminal: PASS. Available indices `[0]`; camera 0; requested and actual 1280×720; 221 frames in 7.7 s = 28.6 FPS average (includes start-up); 0 failed reads. Visual appearance of the preview was not explicitly reported.

- 2026-12-17 Phase 5, run by Claude: `.venv/bin/python -m pytest` → **28 passed, 1 deselected** (the deselected one needs a real camera: `pytest -m camera`). Covers config validation, open success/failure, missing first frame, invalid frames skipped, read retries, disconnection → `CameraDisconnectedError` and release, reconnect success/give-up, strictly increasing timestamps (also across reconnect), measured FPS, context-manager release (also on exception), double open/close, `list_cameras` with mixed working/broken devices.
- 2026-12-17 `pip install -e ".[demo,dev]"` succeeded; `import hand_tracking` works from an unrelated folder (`/private/tmp`), 13 public names.
- 2026-12-17 `scripts/check_camera_manager.py` run by the user: PASS. `list_cameras()` → `[(0, 1920, 1080)]` (camera default size when no size is requested); requested and actual 1280×720; 425 frames in 14.4 s = 29.5 FPS overall, measured FPS 29.8; average `read()` 14.5 ms (mostly waiting for the camera's next frame at ~30 FPS, not processing cost); 0 disconnects; camera released.
- 2026-12-17 `pytest -m camera` run by the user: **1 passed** (real camera, 30 frames, strictly increasing timestamps).

- 2026-12-17 Phase 6, run by Claude: `pytest` → **57 passed, 1 skipped, 1 deselected**. New detection tests (real model, synthetic images): config validation; model path lookup (default, explicit missing, env var); open/close idempotent; detect before open raises; 5 invalid frame types rejected; blank frames → 0 hands in video and image modes; RGB input; non-contiguous view; input frame unchanged (byte-for-byte); non-increasing timestamps tolerated; changing frame sizes; MediaPipe-output conversion with fake objects (best category, visibility/presence, missing world landmarks, malformed hand skipped). Skipped: `test_sample_photo_with_hands` (no `tests/data/hands_sample.jpg` yet).
- 2026-12-17 `scripts/download_model.py`, run by Claude: existing verified file → no download; fresh download to a scratch folder → SHA-256 matches; corrupted file → re-downloaded and verified.
- 2026-12-17 import time, run by Claude: `import hand_tracking` 507–516 ms before lazy loading, 78 ms after (`cv2`+`numpy` alone ~75 ms).
- 2026-12-17 `scripts/check_handedness.py` run by the user (camera 0, 1280×720, un-mirrored frames to the detector), 90 frames per step:
  - left_only: every frame had a hand labelled Left (90/90); 73 frames also had a second hand labelled Right — user confirmed the right hand was visible (on the keyboard), so this was a correct detection.
  - right_only: 90/90 frames one hand labelled Right.
  - both (uncrossed): 2 hands in 83/90; one Left + one Right in 83/83; 'Left' wrist on the image's right side (= user's left in an un-mirrored image) 83/83.
  - both_crossed: 2 hands in 82/90; one Left + one Right in 82/82; 'Left' wrist on the image's right side 82/82 — the user reports the on-screen labels **stayed on the correct hands** while crossed. Because the 'Left' wrist was still on the image's right side in every frame, the wrists were probably not fully crossed past each other; behaviour with fully crossed wrists remains a limitation to watch in Phase 8.
  - both_backs: 2 hands in 83/90; one Left + one Right in 83/83; position-consistent 83/83.
  - Detection time with real hands: median 10.7 ms, 95th percentile 16.0 ms over 2253 frames (MediaPipe call only, CPU/XNNPACK).
  - `visibility` and `presence` are **not provided** by MediaPipe 1.4.0 hand landmarks (always None).
  - MediaPipe logged once: "Using NORM_RECT without IMAGE_DIMENSIONS is only supported for the square ROI…" (W0000, landmark_projection_calculator). Effect on accuracy for 16:9 frames unknown; to investigate in Phase 7.
  - Mean handedness scores 0.96–1.00.

- 2026-12-17 Phase 7, run by Claude: `pytest` → **107 passed, 1 skipped, 1 deselected**. New: coordinate round trips at 3 frame sizes, mirroring (self-inverse, normalized/pixel agree), in-frame flags, integer pixel indexing, out-of-frame points kept and flagged with clipped bounding box, z pass-through, mirrored input swaps side but not coordinates; landmark names/ids, 10 unique fingertip ids, label→side incl. mirrored/unknown, both/left-only/right-only/no hands, detection order irrelevant, duplicate labels (higher score kept), 21 landmarks per hand not mixed between hands, all 10 fingertips mapped to landmarks 4/8/12/16/20 with correct pixels, named shortcuts, LOST fingertips have no coordinates, 6 hand rotations, `select_points`, immutability and read-only arrays. All on synthetic hands (`tests/fakes.py`).
- 2026-12-17 `scripts/check_fingertips.py` run by the user (1280×720): 436 frames, hands per frame 0/1/2 = 151/88/197 (hands were not always in view). Each hand's 5 fingertips were valid in exactly the same frames (LEFT 215/436, RIGHT 267/436), as designed. Detect + landmarks + fingertips: median 10.3 ms, 95th percentile 16.2 ms (Phase 6 detection-only run: 10.7 / 16.0 ms — no measurable added cost from processing; different sessions, so not a precise subtraction).
  - Non-square experiment (IMAGE mode, original 16:9 vs letterboxed square, 48 hand detections): all landmarks mean 0.6 px, median 0.1 px, max 5.4 px; fingertips mean 0.5 px, median 0.1 px, 95th percentile 2.4 px. **Conclusion: MediaPipe's NORM_RECT warning has no practical effect on 16:9 frames; no letterboxing needed.**
  - User confirmed visually: all 10 fingertip labels sat on the correct fingers.

- 2026-12-17 Phase 8, run by Claude: `pytest` → **150 passed, 1 skipped, 1 deselected** (43 new tracking tests): One Euro (constant input unchanged, jitter ÷3+ when still, beta halves lag at 1 frame-width/s, non-increasing time, reset), EMA/pass-through, config validation; both/left/right/no hands; first frame = measurement; HELD for 1–3 frames with HELD fingertips then None; hold_ms limit; hold disabled; recovery starts fresh (filter reset); recently_lost then cleared; short label flip ignored then accepted on 3rd frame; far-away label change = different hand; duplicate labels by continuity and by score; crossing hands with distinct labels; 4 orientations; tracker jitter ÷2+; large jump resets filter; live config change; reset; all 8 states incl. priority of TRACKING_LOST, missing selected fingertip, all_landmarks flag.
- 2026-12-17 `scripts/check_tracking.py` run by the user. Results (each line a separate 3 s recording):
  - still: none 5.44 and 7.19 px/frame raw; EMA 0.5 raw 12.90 → 11.08 (−14%); One Euro (1.0, 5.0) raw 3.31 → 2.11 (−36%).
  - move: none lag 0.0 px at 34.0 px/frame; EMA 0.5 lag 31.9 px at 40.8 px/frame; One Euro (1.0, 5.0) lag 34.3 px at 39.5 px/frame.
  - states: NO_HANDS 2825, ONE_HAND 231, TRACKING_LOST 306, FINGERTIPS_AVAILABLE 1175 frames; 82 HELD hand-frames; frequent FINGERTIPS_AVAILABLE ↔ TRACKING_LOST alternation.
  - **Interpretation (Claude):** (1) raw "still" movement varied 3.3–12.9 px/frame between recordings, so the hands were not truly still and the metric mixes real motion with jitter; settings were measured on different data, so they cannot be compared fairly. (2) One Euro with beta 5.0 lags about 0.9 frame of motion during fast waving (≈ EMA 0.5) — beta is too low: at ~1 frame-width/s, cutoff ≈ 1 + 5 × 0.94 ≈ 5.7 Hz → per-frame weight ≈ 0.54. (3) TRACKING_LOST alternation is consistent with the user pulling hands in and out plus brief detection drop-outs during fast motion; needs the drop-out gap data to decide hold settings.
  - Response: added `scripts/record_session.py` (saves only timestamps, labels, scores, normalized landmarks — no images — to `data/sessions/`, git-ignored) and `scripts/analyze_smoothing.py` (replays the same recording through 24 settings; still jitter, lag vs a 3-frame centred reference, drop-out gap lengths → hold_frames). Analysis verified on a synthetic session only (behaves as expected; synthetic numbers are not evidence).
- 2026-12-17 recorded session `data/sessions/session_20261217_005037.json.gz` (user; 1280×720; still 174, slow 180, fast 173, dropout 137 frames), analysed by Claude with `scripts/analyze_smoothing.py` (a drift-insensitive noise metric — RMS of the second difference ÷ √6 — was added after the first run showed the frame-to-frame metric was dominated by real drift):
  - Raw: still noise **0.60 px** per axis; still drift 2.70 px/frame; slow motion 15.6 px/frame; fast motion 55.1 px/frame. Lag is measured against a 3-frame centred reference, so "none" sets the floor: slow 1.3 px, fast 7.7 px.
  - Selected rows (noise / slow lag / fast lag): none 0.60 / 1.3 / 7.7; EMA 0.5 0.21 / 12.6 / 38.0; One Euro (1.0, 5) [old default] 0.16 / 16.5 / 43.0; One Euro (0.3, 80) 0.41 / 3.7 / 13.2; **One Euro (0.5, 40) 0.34 / 5.6 / 16.9**; One Euro (1.0, 20) 0.28 / 8.0 / 22.0.
  - **Decision: defaults `min_cutoff=0.5`, `beta=40`** — noise −43%, extra lag over the floor ≈ 4 px slow and ≈ 9 px fast (≈ 0.17 frame ≈ 6 ms at 55 px/frame). The old default (1.0, 5) lagged by ~35 px extra during fast motion. Raw noise is small, so heavier smoothing would buy little and cost lag.
  - Detection gaps: three 1-frame gaps (spurious drop-outs) and nine gaps of 6–9 frames (the user deliberately removing a hand). **Decision: keep `hold_frames=3`, `hold_ms=150`** — bridges all observed spurious gaps, and deliberate removals become LOST after ≤ 150 ms.
  - Limitation: one session, one person, one lighting condition, short distance.
  - `pytest` after changing defaults: 150 passed, 1 skipped, 1 deselected.
  - User confirmed visually with `scripts/check_tracking.py`: tuned defaults look steady and responsive.

- 2026-12-17 Phase 9, run by Claude: `pytest` → **211 passed, 1 skipped, 1 deselected** (61 new geometry tests): normal square; all 24 input orders give the same outline and correct `source_order`; 10 rotations (clockwise, simple, start corner); crossed "bow-tie" input untangled; default fingertip layout and a crossed variant give the same outline; missing (None and NaN); near and exact duplicates; fully and nearly collinear; non-convex rejected by default and allowed by config; 500 random point sets never yield a self-intersecting result; small; area-fraction threshold; full-frame; out of bounds (clipped bounding box, vertices unmoved, allowed by config); no frame size; multiple issues at once; NumPy input and bad shapes; read-only result; config validation and 4 other fingertip combinations; low-level intersection/convexity helpers. One test expectation of mine was wrong (assumed the default fingertip order crosses for that layout; it does not) — test corrected, code unchanged.
- 2026-12-17 timing, run by Claude: `build_quadrilateral` median 0.153 ms, 95th percentile 0.160 ms (2000 runs, this Mac).
- 2026-12-17 `scripts/check_quadrilateral.py` run by the user (default fingertips only; presets 2–4 not tried live):
  - frames per state: NO_HANDS 3010, ONE_HAND 756, QUADRILATERAL_VALID 2014, QUADRILATERAL_INVALID 161, TRACKING_LOST 508.
  - issues while the 4 fingertips were available: OUT_OF_BOUNDS 108, COLLINEAR 41, DUPLICATE_POINTS 23, NON_CONVEX 21, TOO_SMALL 8. (MISSING_POINTS is by definition not counted there; SELF_INTERSECTING never occurred, as expected for the safety check.)
  - **2161 frames** had fingertips arriving in a crossing order (default order LEFT_THUMB, LEFT_INDEX, RIGHT_THUMB, RIGHT_INDEX) — geometric ordering fixed every one; connecting fingertips in detection order would have been wrong almost all the time.
  - User confirmed visually: green/red results matched expectations for every pose tried.
  - `build_quadrilateral` live: median 0.009 ms (most frames had missing points → immediate return), 95th percentile 0.243 ms (full build).

- 2026-12-17 Phase 10, run by Claude: `pytest` → **240 passed, 1 skipped, 1 deselected** (29 new selection tests): square mask exactly 40,000 px with correct edges; 10 random quads match a brute-force pixel-centre reference pixel-for-pixel; diamond mask count within 1% of polygon area; clipping fully/partly outside; cut-out copies exact pixels, alpha matches mask, no colour in transparent pixels, partly/fully outside frame; bad frames rejected; axis-aligned rectangle warps to an exact pixel copy; a synthetic card under a known perspective is recovered (mean abs diff < 8); matrix maps vertices to corners and back; default size and cap; out-of-frame warp area black; `make_selection` flags, None for invalid quad; original frame unchanged (SHA-256) and outputs share no memory and are read-only; mask/cut-out alignment; config validation.
- 2026-12-17 timing at 1280x720, run by Claude (synthetic frame, quad area 152,800 px²): `create_mask` median 1.57 ms; `extract_region` 1.60 ms; `warp_to_rectangle` 0.13 ms (500x306 output); `make_selection` with all three 3.40 ms (95th 3.54 ms).
- 2026-12-17 `scripts/check_selection.py` run by the user: 1639 frames, 599 with a valid quadrilateral; all three outputs on at the end; `make_selection` median 1.23 ms, 95th percentile 2.24 ms over 599 frames (lower than the 3.40 ms synthetic benchmark, which used a larger 152,800 px² quad — mask and cut-out cost grow with the rows/area the quad covers; the toggles may also have been off for some frames). No samples saved.
- 2026-12-17 user report: Cut-out/mask looked like the **wrong area or offset**, Perspective looked **stretched or squashed** (no further detail yet). Investigation so far (run by Claude): OpenCV's Cocoa windows resize to each new image size (measured), so the preview windows themselves do not stretch; all unit tests on alignment pass. Likely candidates, not yet confirmed: (a) previews were shown in true camera orientation while the main view is mirrored, so the cut-out looked flipped/offset compared with the main view; (b) the fingertip quadrilateral is not the outline of a flat rectangle, so the warp (size from edge averages) changes proportions. Added to `check_selection.py`: blue mask tint and yellow bounding box on the main view, previews mirrored like the main view by default (V toggles), size captions, full freeze, and S saving frame/view/outputs/exact numbers locally. Added `scripts/analyze_selection_sample.py`: re-checks a saved sample against an independent reference and writes diagnostic images; tested on a synthetic sample (all OK) and on a deliberately corrupted one (3-px shift and 1 mask pixel: reported FAIL).
- 2026-12-17 user rerun: 1163 frames, 300 valid, `make_selection` median 4.57 ms / 95th 8.03 ms; **no samples saved**. Cause found by Claude: a bug in `check_selection.py` — while frozen, a second `cv2.waitKey` per loop swallowed about half the key presses, and saves were confirmed only in Terminal. Fixed: one key read per loop, green on-screen "SAVED" banner, millisecond-unique sample names. Visual result of the blue-tint overlay not yet reported.
- 2026-12-17 user confirmed: with the updated check (mask tint on the main view, previews mirrored to match it) the selection "looks fine now". No samples were saved, so the earlier impression was not diagnosed with data; the most likely explanation (an inference, not verified) is the orientation mismatch between the mirrored main view and the un-mirrored previews.

- 2026-12-17 Phase 11, run by Claude: `pytest` → **269 passed, 1 skipped, 1 deselected** (29 new engine tests with `FakeHandDetector`): not started, context manager, restart, config type; invalid frames rejected before detection (5 kinds) and invalid timestamp; no hands; both hands → QUADRILATERAL_VALID; read-only fingertips and frozen result; one hand; quad disabled; selection outputs, frame unchanged (SHA-256), outputs independent and read-only, mask/cut-out aligned; selection skipped for invalid quad; timings consistent and fps; colour order and mirrored input passed through; live config changes without reload; smoothing reaches tracker; keep_raw; timestamps bumped and frame index; hand loss HELD → TRACKING_LOST → ONE_HAND; frame-size change; reset; concurrent call refused; `stream()` with fake camera (timestamps, capture_ms, last_result), camera errors propagate, max_fps validated; **real MediaPipe model on blank frames → NO_HANDS (passed, not skipped)**.
- 2026-12-17 timing, run by Claude: real engine on a 1280x720 random-noise frame (no hands), 100 frames: total median 9.50 ms, of which detection 9.46 ms. Real-hand timings: pending the live check.
- 2026-12-17 `scripts/check_engine.py` run by the user (1280x720, real hands, public API only):
  - 1163 frames; states: QUADRILATERAL_VALID 782, ONE_HAND 139, TRACKING_LOST 122, NO_HANDS 74, QUADRILATERAL_INVALID 46.
  - median / 95th percentile ms: detection 10.19 / 15.79; landmarks 0.17 / 0.20; smoothing 0.18 / 0.22; fingertips 0.01 / 0.02; quadrilateral 0.23 / 0.29; mask 2.32 / 2.96, cut-out 2.60 / 3.30, perspective 0.22 / 0.27 (122 frames with selection on); **engine total 10.82 / 16.66** (95th percentile is half of the 33 ms frame budget at 30 FPS).
  - processing rate median 29.9 FPS = the camera's rate (camera-limited, not engine-limited). capture_ms (6.12 / 36.14) is mostly waiting for the camera's next frame.
  - User confirmed visually: green frame, perspective preview and state messages looked right.
  - live change used: selection toggle (1). Fingertip presets 2–4 and reset live: not exercised live (covered by unit tests).

- 2026-12-17 PySide6 APIs used were checked against the installed 6.12.1 before writing (classes present; `Format_BGR888` shows a blue BGR pixel as blue).
- 2026-12-17 Phase 12, run by Claude: `pytest` → **292 passed, 1 skipped, 1 deselected** (23 new): renderer — input unchanged and new array, all layers off = plain copy (and mirrored copy), fingertip drawn at its pixel and mirrored, valid quad filled / invalid not filled but outlined, RGB colour order, status and performance text, config validation, HELD hand dimmed; worker — QImage conversion (BGR/BGRA/gray), frames emitted with capture time, display back-pressure, requests applied between frames, camera switch, camera open failure, disconnect → reconnect and give-up, missing model reported not raised, stop flag; window (offscreen, real QThread) — frames and status shown, previews, presets and custom fingertips (duplicate rejected with message), live changes reach the worker, saving 4 files, camera failure shown and button reset, argument parsing.
- 2026-12-17 smoke run by Claude (offscreen window, real QThread, **real MediaPipe engine**, fake camera of blank 1280x720 frames): 60+ frames, NO_HANDS, detection 9.9 ms, closed cleanly.
- 2026-12-17 user ran `demo/main.py` with the real webcam and hands: "everything works fine" (asked to check: mirrored view with green quadrilateral, cut-out/perspective previews, presets/labels/mirror/smoothing controls, Ctrl+S save, responsiveness and clean close). No timing figures reported from this run. First attempt failed only because it was started from the home folder (must run from the project folder).

- 2026-12-17 Phase 13, run by Claude:
  - GPU delegate check: MediaPipe 1.4.0 creates a Metal device and "Metal-based API from graph" for both models (log lines), i.e. the GPU really is used.
  - `scripts/benchmark.py` (synthetic noise frames, no hands, selection on, 2 alternating rounds x 60 frames) median total ms — 640x480: default 9.47, cpu-2 6.15, cpu-4 5.28, cpu-6 6.07, gpu 5.39; 960x540: 9.49 / 6.13 / 5.30 / 6.07 / gpu 6.72; 1280x720: 9.49 / 6.17 / 5.36 / 6.15 / gpu 9.74; 1920x1080: 9.75 / 6.36 / 5.56 / 6.33 / gpu 16.76. Earlier single run: 1 thread 9.51, 8 threads 6.62.
  - Selection optimization, verified identical: new mask vs old on 403 random/edge shapes → 0 differing pixels (full and region); new cut-out vs old on 300 shapes → 0 differences, also with a given mask. Timing (1280x720, 790x520 bbox): mask 2.63 → 1.27 ms; cut-out 3.44 → 1.48 ms, 0.28 ms with mask given. Phase 10 benchmark repeated: create_mask 1.57 → 0.57, extract_region 1.60 → 0.69, warp 0.13 → 0.14, make_selection all three 3.40 → 0.85 ms.
  - Gap review: listed public functions/classes not referenced by any test; added `tests/test_utilities.py` (33 tests: FpsMeter, backend mapping, filter factory, bounds/distance helpers, clipped bounding rect, 25 extra mask-vs-reference cases with off-frame edges, sliver/edge-column cases, region mask = full-mask crop, cut-out with given mask identical and validated).
  - `pytest` → **325 passed, 1 skipped, 1 deselected**.
- 2026-12-17 live benchmark run by the user (`--source camera`, 1280x720, both hands in the frame gesture, 40 measured frames per setting, 1 round, selection on), median (95th) ms:
  - MediaPipe default threads: detection 10.05 (10.78), total 11.50 (12.42)
  - 4 CPU threads: detection **7.22 (7.49)**, total **8.64 (9.29)** — 28% less detection time
  - GPU (Metal): detection 14.83 (16.05), total 16.32 (17.56) — slower
  - other stages 0.63–0.64 ms; selection (all three outputs) 0.72–0.86 ms with real hands (Phase 11 live, before optimization: about 5.1 ms).
  - First attempt had no preview window, so the user could not see whether both hands were in view; a preview was added (commit 4326c3a).
- 2026-12-17 decision and check, run by Claude: `DetectionConfig.cpu_num_threads` default = min(4, CPU cores) (new test; `None` = MediaPipe's own default). `pytest` → **326 passed, 1 skipped, 1 deselected**. Synthetic benchmark at 1280x720, 2 rounds: MediaPipe default 9.48 ms total → new package default 5.40 ms.

- 2026-12-17 Phase 14, run by Claude:
  - packaged model download: already present → no download; fresh download → verified; corrupted file → replaced and verified; old script wrapper works; lookup from another folder.
  - 6 new model-download tests (local file:// URLs, no network) and 9 docs/example tests (reference up to date; all 5 examples compile; example 04 writes 4 images with transparency; example 02 turns a 12-frame synthetic video into a 13-row CSV with video-clock timestamps and an annotated video; unreadable video reported). Found and fixed: function memory addresses made the generated reference differ between runs.
  - example 04 output inspected visually (synthetic image): the tilted card is flattened upright and readable.
  - every code snippet in `docs/integration_guide.md` run against the fake detector: all names and attributes exist.
  - fresh environment: new Python 3.14 venv, `pip install <project folder>` (non-editable) → hand-tracking-engine 0.1.0 with mediapipe 1.4.0, numpy 2.5.5, opencv-contrib 5.1.0.95, no PySide6; from an unrelated folder: imports the installed copy without loading MediaPipe; missing model gives the download command; `python -m hand_tracking.model_download` saved ./models/ and verified; engine ran (NO_HANDS, detection 5.3 ms, 4 threads), renderer and geometry worked. Environment deleted afterwards.
  - `pytest` → **341 passed, 1 skipped, 1 deselected**.
- 2026-12-17 user ran webcam examples 01, 03 and 05 with real hands: "all three examples work fine".

## Known bugs

None.

## Unverified items

- Disconnect/reconnect on real hardware (the optional lid test was not performed; covered only by fake-camera tests).

- Quadrilateral: other fingertip combinations verified only by unit tests (not tried live).
- Selection: the user's earlier "wrong area / stretched" report was not reproduced with saved samples; resolved only by the user's visual confirmation after the preview changes. Perspective proportions are estimated from edge lengths (no camera calibration), so a quad that is not a photographed rectangle can look stretched — by design, documented.
- Handedness with wrists fully crossed past each other (partly crossed: labels correct per user). Tracker trusts distinct labels; repairs only single-hand flips and duplicate labels.
- Detection of real hands has no automated test until a sample photo exists (user has not saved one).
- MediaPipe GPU delegate from Python on macOS: not documented; CPU is the default plan.

## Outstanding questions

None blocking.

## Next actions

Project complete. Possible future work (not started): real-camera unplug/reconnect test with an external webcam; a real hand photo for the skipped detection test; testing on Windows/Linux and other Python versions; camera calibration for metric proportions.
