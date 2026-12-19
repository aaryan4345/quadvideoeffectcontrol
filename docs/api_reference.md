# API reference

`hand_tracking` version 0.1.0. **Generated from the code** by `scripts/generate_api_reference.py` — do not edit by hand.

Everything below is importable directly: `from hand_tracking import HandTrackingEngine`.
For a guided introduction see [integration_guide.md](integration_guide.md).

## Contents

- [Engine](#engine)
- [Configuration](#configuration)
- [Hands and fingertips](#hands-and-fingertips)
- [Tracking state](#tracking-state)
- [Quadrilateral and selection](#quadrilateral-and-selection)
- [Camera](#camera)
- [Drawing](#drawing)
- [Video effects](#video-effects)
- [Coordinates](#coordinates)
- [Lower-level building blocks](#lower-level-building-blocks)
- [Errors](#errors)
- [Model download](#model-download)

## Engine

The main entry point: one call per frame.

### `HandTrackingEngine`

```python
HandTrackingEngine(config: EngineConfig | None = None, *, detector: HandDetector | None = None) -> None
```

Detect, track and select with hands, one frame at a time.

**Args**

- config: all settings; defaults to `EngineConfig()`.
- detector: optional object following the `HandDetector` protocol (`open`, `close`, `is_open`, `detect`). Defaults to the MediaPipe detector built from `config.detection`. Mainly for tests or for plugging in another hand model.

**Members**

- `config` (property)
- `is_running` (property)
- `frames_processed` (property)
- `last_result` (property)
- `start() -> None` — Load the model. Raises `ModelNotFoundError` if it cannot be found.
- `stop() -> None` — Release the model. Safe to call more than once.
- `restart(detection: DetectionConfig | None = None) -> None` — Reload the detector, optionally with new detection settings; tracks are reset.
- `__enter__() -> HandTrackingEngine`
- `update_config(*, smoothing: SmoothingConfig | None = None, quadrilateral: QuadrilateralConfig | None = None, selection: SelectionConfig | None = None) -> None` — Change settings live, without reloading the model. Applies from the next frame.
- `reset() -> None` — Forget tracked hands, filters and counters (e.g. after switching video source).
- `status() -> TrackingStatus` — Current headline status; `INITIALIZING` until the first frame is processed.
- `process_frame(frame: np.ndarray, timestamp_ms: int | None = None) -> FrameResult` — Run the full pipeline on one frame.
- `stream(camera: CameraManager, max_fps: float | None = None) -> Iterator[tuple[np.ndarray, FrameResult]]` — Read from `camera`, process, and yield `(frame, result)` until the loop is broken.

### `EngineConfig`

Everything `HandTrackingEngine` needs, in one validated object.

**Attributes**

- detection: model, number of hands, confidences, delegate. Changing it needs `engine.restart(detection=...)` (the model is reloaded).
- smoothing: filtering and hold/loss behaviour (changeable live).
- quadrilateral: which 4 fingertips and the validation thresholds; `enabled=False` skips geometry and selection (changeable live).
- selection: optional mask / cut-out / perspective (changeable live).
- color_order: channel order of the frames you pass in, `"bgr"` (OpenCV) or `"rgb"`. Cut-outs keep this order (BGRA or RGBA).
- input_is_mirrored: set `True` if you pass selfie-style mirrored frames; left/right labels are then swapped back so `LEFT` is still the user's real left hand. Coordinates are never flipped.
- keep_raw: also return the unsmoothed hands in `FrameResult`.

| Field | Type | Default |
|---|---|---|
| `detection` | `DetectionConfig` | `DetectionConfig()` |
| `smoothing` | `SmoothingConfig` | `SmoothingConfig()` |
| `quadrilateral` | `QuadrilateralConfig` | `QuadrilateralConfig()` |
| `selection` | `SelectionConfig` | `SelectionConfig()` |
| `color_order` | `Literal[bgr, rgb]` | `'bgr'` |
| `input_is_mirrored` | `bool` | `False` |
| `keep_raw` | `bool` | `False` |

### `FrameResult`

Everything the engine found in one frame.

All coordinates refer to the exact array passed to `process_frame`.

**Attributes**

- frame_index: 0 for the first frame after `start()`/`reset()`.
- timestamp_ms: the (strictly increasing) timestamp used for this frame.
- frame_size: `(width, height)`.
- left_hand / right_hand: the user's real left / right hand (smoothed), or `None`.
- fingertips: all 10 `FingertipId` keys, always present; check `.valid`.
- status: headline state plus detailed flags.
- quadrilateral: `None` when disabled in the config.
- selection: `None` when no output is enabled or the quadrilateral is invalid.
- timings: per-stage durations.
- raw_left_hand / raw_right_hand: unsmoothed hands, only with `keep_raw=True`.

| Field | Type | Default |
|---|---|---|
| `frame_index` | `int` | required |
| `timestamp_ms` | `int` | required |
| `frame_size` | `FrameSize` | required |
| `left_hand` | `Hand \| None` | required |
| `right_hand` | `Hand \| None` | required |
| `fingertips` | `Mapping[FingertipId, Fingertip]` | required |
| `status` | `TrackingStatus` | required |
| `quadrilateral` | `Quadrilateral \| None` | required |
| `selection` | `Selection \| None` | required |
| `timings` | `Timings` | required |
| `raw_left_hand` | `Hand \| None` | `None` |
| `raw_right_hand` | `Hand \| None` | `None` |

**Members**

- `hands` (property)
- `quadrilateral_valid` (property)
- `fingertip(fingertip_id: FingertipId) -> Fingertip`
- `hand(side: HandSide) -> Hand | None`

### `Timings`

Per-stage durations of one `process_frame` call, in milliseconds.

A stage that did not run (disabled, or skipped because the quadrilateral
was invalid) is `None`. `capture_ms` is filled only by
`HandTrackingEngine.stream`. `fps` is the engine's processing rate over
recent frames (wall clock; `None` for the first frame).

| Field | Type | Default |
|---|---|---|
| `detection_ms` | `float` | required |
| `landmark_ms` | `float` | required |
| `smoothing_ms` | `float` | required |
| `fingertip_ms` | `float` | required |
| `quadrilateral_ms` | `float \| None` | required |
| `mask_ms` | `float \| None` | required |
| `extraction_ms` | `float \| None` | required |
| `perspective_ms` | `float \| None` | required |
| `total_ms` | `float` | required |
| `capture_ms` | `float \| None` | `None` |
| `fps` | `float \| None` | `None` |

## Configuration

All settings objects are frozen and validated on creation (invalid values raise `ConfigurationError`). Change one with `dataclasses.replace`.

### `DetectionConfig`

Settings for the MediaPipe hand landmark detector.

**Attributes**

- model_path: path to `hand_landmarker.task`. `None` searches, in order: the `HAND_TRACKING_MODEL` environment variable, `./models/` in the current folder, and `models/` in this project's folder.
- num_hands: maximum hands to detect (1 or 2).
- min_hand_detection_confidence: palm detector threshold, 0..1.
- min_hand_presence_confidence: below this, a tracked hand is re-detected, 0..1.
- min_tracking_confidence: frame-to-frame tracking threshold, 0..1.
- running_mode: `"video"` for a stream of related frames (uses tracking between frames, needs increasing timestamps) or `"image"` for unrelated still images (detects from scratch each time).
- delegate: `"cpu"` (default) or `"gpu"`. On an Apple M5 the GPU (Metal) works but was measured slower than 4 CPU threads (Phase 13).
- cpu_num_threads: CPU threads for inference. Default: 4, or fewer on a machine with fewer cores (measured fastest in Phase 13: detection with real hands 7.2 ms vs 10.1 ms with MediaPipe's own default). `None` lets MediaPipe decide.

| Field | Type | Default |
|---|---|---|
| `model_path` | `str \| None` | `None` |
| `num_hands` | `int` | `2` |
| `min_hand_detection_confidence` | `float` | `0.5` |
| `min_hand_presence_confidence` | `float` | `0.5` |
| `min_tracking_confidence` | `float` | `0.5` |
| `running_mode` | `RunningMode` | `'video'` |
| `delegate` | `Delegate` | `'cpu'` |
| `cpu_num_threads` | `int \| None` | `4` |

### `SmoothingConfig`

Stabilisation, hand identity and loss handling.

Smoothing runs on normalized coordinates (fractions of the frame), so the
same settings behave the same at any resolution.

**Attributes**

- method: `"one_euro"` (adaptive, default), `"ema"` or `"none"`.
- min_cutoff: One Euro cutoff (Hz) when the hand is still. Lower = smoother but laggier when moving slowly.
- beta: One Euro speed coefficient. Higher = less lag during fast moves. Units are per (frame-widths per second), see `smoothing.py`.
- d_cutoff: One Euro cutoff (Hz) for the speed estimate.
- alpha: EMA weight of the new value, 0 < alpha <= 1 (1 = no smoothing).
- hold_frames, hold_ms: a hand that disappears is kept as `HELD` for at most this many frames AND milliseconds, then becomes `LOST`.
- lost_display_ms: how long after becoming LOST the state still reports `TRACKING_LOST` (instead of `NO_HANDS` / fewer hands).
- handedness_switch_frames: a single hand whose label flips while it stays where the other side's hand was must keep the new label this many frames in a row before the flip is accepted.
- max_switch_distance: how close (normalized wrist distance) a hand must be to a track's last position to be treated as the same hand.
- jump_reset_distance: if a hand's wrist jumps further than this (normalized) between frames, the filter restarts instead of sliding.

| Field | Type | Default |
|---|---|---|
| `method` | `SmoothingMethod` | `'one_euro'` |
| `min_cutoff` | `float` | `0.5` |
| `beta` | `float` | `40.0` |
| `d_cutoff` | `float` | `1.0` |
| `alpha` | `float` | `0.5` |
| `hold_frames` | `int` | `3` |
| `hold_ms` | `float` | `150.0` |
| `lost_display_ms` | `float` | `500.0` |
| `handedness_switch_frames` | `int` | `3` |
| `max_switch_distance` | `float` | `0.15` |
| `jump_reset_distance` | `float` | `0.25` |

### `QuadrilateralConfig`

Which fingertips form the quadrilateral and how strictly it is validated.

**Attributes**

- enabled: build a quadrilateral each frame.
- fingertips: the four fingertips used, in any order (corners are re-ordered geometrically). Default: both thumbs and both index tips.
- min_area_px: smallest valid area in square pixels.
- min_area_fraction: smallest valid area as a fraction of the frame (0 = off).
- min_vertex_distance_px: corners closer than this count as duplicates.
- collinear_tolerance_px: a corner closer than this to the line through two others makes the shape degenerate.
- allow_non_convex: accept a quadrilateral with a dent (one corner inside the triangle of the other three).
- allow_out_of_bounds: accept corners outside the frame (the selection is then clipped to the frame).

| Field | Type | Default |
|---|---|---|
| `enabled` | `bool` | `True` |
| `fingertips` | `tuple[FingertipId, FingertipId, FingertipId, FingertipId]` | `(<FingertipId.LEFT_THUMB: (<HandSide.LEFT: 'left'>, <Finger.THUMB: 'thumb'>)>, <FingertipId.LEFT_INDEX: (<HandSide.LEFT: 'left'>, <Finger.INDEX: 'index'>)>, <FingertipId.RIGHT_THUMB: (<HandSide.RIGHT: 'right'>, <Finger.THUMB: 'thumb'>)>, <FingertipId.RIGHT_INDEX: (<HandSide.RIGHT: 'right'>, <Finger.INDEX: 'index'>)>)` |
| `min_area_px` | `float` | `400.0` |
| `min_area_fraction` | `float` | `0.0` |
| `min_vertex_distance_px` | `float` | `5.0` |
| `collinear_tolerance_px` | `float` | `3.0` |
| `allow_non_convex` | `bool` | `False` |
| `allow_out_of_bounds` | `bool` | `False` |

### `SelectionConfig`

Optional image outputs for a valid quadrilateral (all off by default).

**Attributes**

- mask: produce a full-frame `uint8` mask (255 inside, 0 outside).
- extract_region: produce a BGRA cut-out of the bounding rectangle with alpha 0 (and black colour) outside the quadrilateral.
- perspective: produce a perspective-corrected rectangular image.
- perspective_size: `(width, height)` of that image; `None` uses the average lengths of opposite quadrilateral edges.
- perspective_max_side: upper limit for the automatic size (pixels).

| Field | Type | Default |
|---|---|---|
| `mask` | `bool` | `False` |
| `extract_region` | `bool` | `False` |
| `perspective` | `bool` | `False` |
| `perspective_size` | `tuple[int, int] \| None` | `None` |
| `perspective_max_side` | `int` | `2048` |

**Members**

- `any_enabled` (property)

### `CameraConfig`

Settings for `CameraManager`.

**Attributes**

- index: OpenCV camera index (0 is usually the built-in camera).
- width, height: requested frame size in pixels. The camera may choose a different size; `CameraManager.actual_resolution` reports what it really delivers. `None` keeps the camera's default.
- fps: requested capture rate. Many cameras ignore this. `None` keeps the default. Processing rate limits belong to the engine, not here.
- backend: OpenCV capture backend. `"auto"` picks AVFoundation on macOS and OpenCV's default elsewhere.
- open_timeout_s: how long `open()` waits for the first frame.
- max_consecutive_failures: failed reads in a row before `read()` raises `CameraDisconnectedError`.
- retry_delay_s: pause between failed read attempts.

| Field | Type | Default |
|---|---|---|
| `index` | `int` | `0` |
| `width` | `int \| None` | `1280` |
| `height` | `int \| None` | `720` |
| `fps` | `float \| None` | `None` |
| `backend` | `CameraBackend` | `'auto'` |
| `open_timeout_s` | `float` | `5.0` |
| `max_consecutive_failures` | `int` | `30` |
| `retry_delay_s` | `float` | `0.01` |

### `RenderConfig`

Which layers to draw and how. Colours are given as (B, G, R).

**Attributes**

- landmarks, connections, fingertips: hand drawing layers.
- fingertip_labels: short names such as `L-In` next to each fingertip.
- coordinates: pixel coordinates (in the processed frame) next to each fingertip.
- quadrilateral_outline / quadrilateral_fill: valid quad outline and translucent fill (`fill_alpha`). An invalid quad is drawn dashed red with the reason and never filled.
- effect: restyle the inside of a valid quadrilateral with a video effect (one of `effect_names()`, e.g. `"grayscale"`, `"cartoon"`, `"pencil"`). `"none"` (default) leaves the picture as it is. While an effect is on, the translucent fill is not drawn over it.
- status_text: the headline state and message (top bar).
- performance: FPS and timings (bottom-left).
- mirror_display: flip like a selfie view (drawings follow).
- color_order: `"bgr"` (OpenCV) or `"rgb"` — the order of the frames you pass in; colours are converted so they look the same.

| Field | Type | Default |
|---|---|---|
| `landmarks` | `bool` | `True` |
| `connections` | `bool` | `True` |
| `fingertips` | `bool` | `True` |
| `fingertip_labels` | `bool` | `False` |
| `coordinates` | `bool` | `False` |
| `quadrilateral_outline` | `bool` | `True` |
| `quadrilateral_fill` | `bool` | `True` |
| `fill_alpha` | `float` | `0.25` |
| `effect` | `str` | `'none'` |
| `status_text` | `bool` | `True` |
| `performance` | `bool` | `True` |
| `mirror_display` | `bool` | `False` |
| `color_order` | `Literal[bgr, rgb]` | `'bgr'` |
| `left_color` | `Color` | `(0, 140, 255)` |
| `right_color` | `Color` | `(255, 160, 0)` |
| `valid_color` | `Color` | `(0, 220, 0)` |
| `invalid_color` | `Color` | `(0, 0, 255)` |
| `line_thickness` | `int` | `2` |
| `font_scale` | `float` | `0.55` |

## Hands and fingertips

### `Hand`

One tracked hand with all 21 landmarks and its 5 fingertips.

**Attributes**

- side: the person's own hand (after any mirroring correction).
- handedness_score: model confidence in `side`, 0..1.
- landmarks: 21 `Landmark` objects; `landmarks[i].id == i`.
- fingertips: 5 `Fingertip` objects, thumb to pinky.
- frame_size: `(width, height)` of the frame the coordinates refer to.
- bounding_box: `(x, y, w, h)` integer pixels around all landmarks, clipped to the frame.
- world_landmarks: read-only `(21, 3)` array in metres (origin at the hand's centre) or `None`.
- raw_label: the detector's label before mirroring correction.
- status / frames_since_seen: `FRESH` and 0 for a hand detected in this frame; the tracker (Phase 8) uses `HELD` for a recently lost hand.

| Field | Type | Default |
|---|---|---|
| `side` | `HandSide` | required |
| `handedness_score` | `float` | required |
| `landmarks` | `tuple[Landmark, ...]` | required |
| `fingertips` | `tuple[Fingertip, ...]` | required |
| `frame_size` | `FrameSize` | required |
| `bounding_box` | `tuple[int, int, int, int]` | required |
| `world_landmarks` | `np.ndarray \| None` | `None` |
| `raw_label` | `str` | `''` |
| `status` | `PointStatus` | `<PointStatus.FRESH: 'fresh'>` |
| `frames_since_seen` | `int` | `0` |

**Members**

- `landmark(name: LandmarkName | int) -> Landmark`
- `fingertip(finger: Finger) -> Fingertip`
- `wrist` (property)
- `thumb_tip` (property)
- `index_tip` (property)
- `middle_tip` (property)
- `ring_tip` (property)
- `pinky_tip` (property)
- `all_landmarks_in_frame` (property)

### `Landmark`

One of the 21 points of a hand.

**Attributes**

- id: 0..20, equal to `int(name)`.
- normalized: `(x, y)` as fractions of image width/height (see `core.coordinates`).
- pixel: `(x, y)` in pixels of the processed frame (floats).
- z: relative depth (wrist = 0, negative = closer). Not metric.
- in_frame: whether `normalized` lies inside the image.
- visibility, presence: per-point scores if the detector provides them. MediaPipe 1.4.0 does not (verified 2026-12-17), so these are `None`.

| Field | Type | Default |
|---|---|---|
| `id` | `int` | required |
| `name` | `LandmarkName` | required |
| `normalized` | `Point` | required |
| `pixel` | `Point` | required |
| `z` | `float` | required |
| `in_frame` | `bool` | required |
| `visibility` | `float \| None` | `None` |
| `presence` | `float \| None` | `None` |

### `Fingertip`

One fingertip with its identity, coordinates and status.

When `status` is `LOST` the coordinates are `None` and must not be used.
`confidence` is the hand-level handedness score (MediaPipe gives no
per-point confidence).

| Field | Type | Default |
|---|---|---|
| `id` | `FingertipId` | required |
| `normalized` | `Point \| None` | required |
| `pixel` | `Point \| None` | required |
| `z` | `float \| None` | required |
| `in_frame` | `bool \| None` | required |
| `status` | `PointStatus` | required |
| `confidence` | `float \| None` | required |

**Members**

- `side` (property)
- `finger` (property)
- `landmark_id` (property)
- `valid` (property) — True when the coordinates may be used (`FRESH` or `HELD`).
- `lost(cls, fingertip_id: FingertipId) -> Fingertip`

### `FingertipId`

One of the 10 fingertips, e.g. `FingertipId.LEFT_INDEX`.

Members: `LEFT_THUMB`, `LEFT_INDEX`, `LEFT_MIDDLE`, `LEFT_RING`, `LEFT_PINKY`, `RIGHT_THUMB`, `RIGHT_INDEX`, `RIGHT_MIDDLE`, `RIGHT_RING`, `RIGHT_PINKY`

### `HandSide`

The person's own hand: LEFT is always the user's real left hand.

Members: `LEFT`, `RIGHT`

### `Finger`

Create a collection of name/value pairs.

Example enumeration:

>>> class Color(Enum):
...     RED = 1
...     BLUE = 2
...     GREEN = 3

Access them by:

- attribute access:

  >>> Color.RED
  <Color.RED: 1>

- value lookup:

  >>> Color(1)
  <Color.RED: 1>

- name lookup:

  >>> Color['RED']
  <Color.RED: 1>

Enumerations can be iterated over, and know how many members they have:

>>> len(Color)
3

>>> list(Color)
[<Color.RED: 1>, <Color.BLUE: 2>, <Color.GREEN: 3>]

Methods can be added to enumerations, and members can have their own
attributes -- see the documentation for details.

Members: `THUMB`, `INDEX`, `MIDDLE`, `RING`, `PINKY`

### `LandmarkName`

The 21 hand landmarks; the value is the landmark id (MediaPipe numbering).

Members: `WRIST`, `THUMB_CMC`, `THUMB_MCP`, `THUMB_IP`, `THUMB_TIP`, `INDEX_MCP`, `INDEX_PIP`, `INDEX_DIP`, `INDEX_TIP`, `MIDDLE_MCP`, `MIDDLE_PIP`, `MIDDLE_DIP`, `MIDDLE_TIP`, `RING_MCP`, `RING_PIP`, `RING_DIP`, `RING_TIP`, `PINKY_MCP`, `PINKY_PIP`, `PINKY_DIP`, `PINKY_TIP`

### `PointStatus`

How current a hand or point is.

Members: `FRESH`, `HELD`, `LOST`

## Tracking state

### `TrackingState`

Headline state of a frame; see `tracking.tracking_state` for the rules.

Members: `INITIALIZING`, `NO_HANDS`, `ONE_HAND_DETECTED`, `BOTH_HANDS_DETECTED`, `FINGERTIPS_AVAILABLE`, `QUADRILATERAL_VALID`, `QUADRILATERAL_INVALID`, `TRACKING_LOST`

### `TrackingStatus`

Detailed facts about a frame plus one headline `state`.

**Attributes**

- state: the single most relevant `TrackingState`.
- hands_detected: hands measured in this frame (`FRESH` only), 0-2.
- left_available, right_available: hand usable (`FRESH` or `HELD`).
- left_status, right_status: `FRESH`, `HELD` or `LOST`.
- all_landmarks_available: at least one hand is available and every landmark of every available hand lies inside the frame.
- fingertips_available: the valid fingertips.
- selected_fingertips_available: all fingertips chosen for the quadrilateral are valid.
- quadrilateral_valid: a valid quadrilateral exists (False when disabled).
- message: a short human-readable explanation.

| Field | Type | Default |
|---|---|---|
| `state` | `TrackingState` | required |
| `hands_detected` | `int` | required |
| `left_available` | `bool` | required |
| `right_available` | `bool` | required |
| `left_status` | `PointStatus` | required |
| `right_status` | `PointStatus` | required |
| `all_landmarks_available` | `bool` | required |
| `fingertips_available` | `frozenset` | required |
| `selected_fingertips_available` | `bool` | required |
| `quadrilateral_valid` | `bool` | required |
| `message` | `str` | required |

### `evaluate_status`

```python
evaluate_status(*, initialized: bool, left: Hand | None, right: Hand | None, fingertips: Mapping[FingertipId, Fingertip], selected: Sequence[FingertipId] = (), recently_lost: Collection[HandSide] = (), quadrilateral_enabled: bool = False, quadrilateral_valid: bool | None = None, quadrilateral_issue: str = ) -> TrackingStatus
```

Compute the `TrackingStatus` for one frame from plain facts.

## Quadrilateral and selection

Usable on their own with any four points and any image.

### `Quadrilateral`

Four ordered corners and the result of validating them.

**Attributes**

- vertices: read-only `(4, 2)` float64 pixel array, ordered clockwise on screen (image y points down) starting from the corner nearest the top-left; `None` if points were missing.
- source_order: for each vertex, the index of the input point it came from.
- valid: True if no disqualifying issue was found.
- issues: every issue found (including ones the config allows).
- area: area in square pixels (0 when vertices is None).
- is_convex: True for a convex quadrilateral.
- input_crossed: connecting the inputs in the given order would make crossing edges (e.g. crossed hands); ordering fixed this.
- bounding_rect: `(x, y, w, h)` integer pixels around the vertices, clipped to the frame when the frame size is known; `None` if no vertices.

| Field | Type | Default |
|---|---|---|
| `vertices` | `np.ndarray \| None` | required |
| `source_order` | `tuple[int, ...]` | required |
| `valid` | `bool` | required |
| `issues` | `tuple[QuadIssue, ...]` | required |
| `area` | `float` | required |
| `is_convex` | `bool` | required |
| `input_crossed` | `bool` | required |
| `bounding_rect` | `tuple[int, int, int, int] \| None` | required |

**Members**

- `message` (property)

### `QuadIssue`

Why a quadrilateral is invalid (several can apply at once).

Members: `MISSING_POINTS`, `DUPLICATE_POINTS`, `COLLINEAR`, `SELF_INTERSECTING`, `NON_CONVEX`, `TOO_SMALL`, `OUT_OF_BOUNDS`

### `Selection`

Image outputs for a valid quadrilateral. Disabled outputs are `None`.

All arrays are new buffers (never views of the input frame) and read-only.

**Attributes**

- bounding_rect: `(x, y, w, h)` pixels, clipped to the frame.
- mask: `(H, W)` `uint8` full-frame mask; `mask[y, x]` matches `frame[y, x]`.
- region_bgra: `(h, w, 4)` cut-out of `bounding_rect`; pixel `region_bgra[r, c]` is `frame[y + r, x + c]`; alpha 0 outside.
- warped: perspective-corrected image (`(h, w, 3)`, same colour order as the frame).
- warp_matrix: `3 x 3` matrix mapping frame pixel coordinates to `warped` pixel coordinates (invert it to map back).

| Field | Type | Default |
|---|---|---|
| `bounding_rect` | `tuple[int, int, int, int]` | required |
| `mask` | `np.ndarray \| None` | `None` |
| `region_bgra` | `np.ndarray \| None` | `None` |
| `warped` | `np.ndarray \| None` | `None` |
| `warp_matrix` | `np.ndarray \| None` | `None` |

### `build_quadrilateral`

```python
build_quadrilateral(points: Sequence[PointLike] | np.ndarray, frame_size: tuple[int, int] | None = None, config: QuadrilateralConfig | None = None) -> Quadrilateral
```

Order and validate four points.

**Args**

- points: four `(x, y)` pixel points (`None` or NaN = missing), in any order.
- frame_size: `(width, height)`; enables the out-of-bounds check, the area-fraction check and clipping of `bounding_rect`.
- config: thresholds; defaults to `QuadrilateralConfig()`.

### `order_vertices`

```python
order_vertices(points: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]
```

Order 4 points around the boundary.

Returns the ordered `(4, 2)` array (clockwise on screen, starting nearest
the top-left) and, for each output vertex, the index of its input point.

### `create_mask`

```python
create_mask(frame_size: tuple[int, int], vertices: np.ndarray) -> np.ndarray
```

Full-frame selection mask.

**Args**

- frame_size: `(width, height)`.
- vertices: `(n, 2)` polygon in pixel coordinates (any order that does not cross itself; parts outside the frame are simply clipped).

**Returns**

- `(height, width)` `uint8` array, 255 inside and 0 outside, aligned
- with the frame so `mask[y, x]` refers to `frame[y, x]`.

### `extract_region`

```python
extract_region(frame: np.ndarray, vertices: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, tuple[int, int, int, int]]
```

Cut out the quadrilateral as a BGRA image of its bounding rectangle.

Returns `(region_bgra, (x, y, w, h))`. `region_bgra[r, c]` corresponds to
`frame[y + r, x + c]`; alpha is 255 inside the quadrilateral and 0
outside, where the colour is also set to black. The region may be empty
(`w` or `h` = 0) if the quadrilateral lies entirely outside the frame.

`mask`: optional full-frame mask from `create_mask` for the same
vertices; passing it avoids computing the mask a second time.

### `make_selection`

```python
make_selection(frame: np.ndarray, quadrilateral: Quadrilateral, config: SelectionConfig) -> Selection | None
```

Build the requested outputs for a valid quadrilateral, or `None`.

Returns `None` when the quadrilateral is invalid or no output is enabled.

### `warp_to_rectangle`

```python
warp_to_rectangle(frame: np.ndarray, vertices: np.ndarray, output_size: tuple[int, int] | None = None, *, max_side: int = 2048) -> tuple[np.ndarray, np.ndarray]
```

Map the quadrilateral's content onto an upright rectangle.

**Args**

- frame: image (any number of channels); never modified.
- vertices: `(4, 2)` ordered vertices in pixels.
- output_size: `(width, height)`; default from edge lengths.
- max_side: cap for the default size.

**Returns**

- `(warped image, matrix)` where `matrix` maps frame coordinates to
- warped-image coordinates. Areas of the quadrilateral outside the frame
- come out black.

### `perspective_matrix`

```python
perspective_matrix(vertices: np.ndarray, output_size: tuple[int, int]) -> np.ndarray
```

3 x 3 matrix mapping the 4 vertices to the corners of a `(width, height)` rectangle.

### `map_points`

```python
map_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray
```

Apply a 3 x 3 perspective matrix to `(n, 2)` points.

## Camera

### `CameraManager`

```python
CameraManager(config: CameraConfig | None = None, *, capture_factory: CaptureFactory | None = None, clock_ms: Callable[[], int] = _monotonic_ms) -> None
```

Open a webcam, read frames, detect disconnection, and release it.

**Example**

```python

with CameraManager(CameraConfig(index=0, width=1280, height=720)) as camera:
    frame = camera.read()
    print(frame.size, camera.measured_fps)
```

**Members**

- `config` (property)
- `is_open` (property)
- `actual_resolution` (property) — `(width, height)` of frames really delivered, or `None` if closed.
- `measured_fps` (property) — Average capture rate over the last 30 frames, or `None` if too few.
- `open() -> None` — Open the camera and wait for its first frame.
- `close() -> None` — Release the camera. Safe to call more than once.
- `reconnect(attempts: int = 3, delay_s: float = 1.0) -> None` — Close and reopen the camera, trying up to `attempts` times.
- `__enter__() -> CameraManager`
- `read() -> CameraFrame` — Return the next frame.

### `CameraFrame`

One captured frame.

**Attributes**

- image: BGR `uint8` array of shape `(height, width, 3)`. Owned by the caller; the manager never touches it again.
- frame_index: 0 for the first frame after `open()`, counting up.
- timestamp_ms: capture time from a monotonic clock, in milliseconds. Strictly increasing for one manager, suitable for MediaPipe.
- capture_ms: time spent inside `read()`, including any retries.

| Field | Type | Default |
|---|---|---|
| `image` | `np.ndarray` | required |
| `frame_index` | `int` | required |
| `timestamp_ms` | `int` | required |
| `capture_ms` | `float` | required |

**Members**

- `size` (property) — `(width, height)` in pixels.

### `CameraInfo`

A camera found by `list_cameras`. OpenCV gives no camera names on macOS.

| Field | Type | Default |
|---|---|---|
| `index` | `int` | required |
| `width` | `int` | required |
| `height` | `int` | required |

### `list_cameras`

```python
list_cameras(max_index: int = 4, backend: str = auto, *, capture_factory: CaptureFactory | None = None) -> list[CameraInfo]
```

Return cameras at indices `0 .. max_index - 1` that open and deliver a frame.

Probing opens each camera briefly, which can take about a second per index
and may turn on the camera light. Indices that fail are skipped.

## Drawing

Optional; never draws on the input frame.

### `Renderer`

```python
Renderer(config: RenderConfig | None = None) -> None
```

Draw a `FrameResult` onto a copy of its frame.

**Members**

- `update_config(**changes) -> None` — Change layers live, e.g. `renderer.update_config(fingertip_labels=True)`.
- `render(frame: np.ndarray, result: FrameResult) -> np.ndarray` — Return a new image with the enabled layers drawn. `frame` is not modified.

### `RenderConfig`

Which layers to draw and how. Colours are given as (B, G, R).

**Attributes**

- landmarks, connections, fingertips: hand drawing layers.
- fingertip_labels: short names such as `L-In` next to each fingertip.
- coordinates: pixel coordinates (in the processed frame) next to each fingertip.
- quadrilateral_outline / quadrilateral_fill: valid quad outline and translucent fill (`fill_alpha`). An invalid quad is drawn dashed red with the reason and never filled.
- effect: restyle the inside of a valid quadrilateral with a video effect (one of `effect_names()`, e.g. `"grayscale"`, `"cartoon"`, `"pencil"`). `"none"` (default) leaves the picture as it is. While an effect is on, the translucent fill is not drawn over it.
- status_text: the headline state and message (top bar).
- performance: FPS and timings (bottom-left).
- mirror_display: flip like a selfie view (drawings follow).
- color_order: `"bgr"` (OpenCV) or `"rgb"` — the order of the frames you pass in; colours are converted so they look the same.

| Field | Type | Default |
|---|---|---|
| `landmarks` | `bool` | `True` |
| `connections` | `bool` | `True` |
| `fingertips` | `bool` | `True` |
| `fingertip_labels` | `bool` | `False` |
| `coordinates` | `bool` | `False` |
| `quadrilateral_outline` | `bool` | `True` |
| `quadrilateral_fill` | `bool` | `True` |
| `fill_alpha` | `float` | `0.25` |
| `effect` | `str` | `'none'` |
| `status_text` | `bool` | `True` |
| `performance` | `bool` | `True` |
| `mirror_display` | `bool` | `False` |
| `color_order` | `Literal[bgr, rgb]` | `'bgr'` |
| `left_color` | `Color` | `(0, 140, 255)` |
| `right_color` | `Color` | `(255, 160, 0)` |
| `valid_color` | `Color` | `(0, 220, 0)` |
| `invalid_color` | `Color` | `(0, 0, 255)` |
| `line_thickness` | `int` | `2` |
| `font_scale` | `float` | `0.55` |

## Video effects

Restyle any BGR image; `RenderConfig(effect=...)` applies one inside the quadrilateral.

### `apply_effect`

```python
apply_effect(image: np.ndarray, name: str) -> np.ndarray
```

Return a restyled copy of a BGR `uint8` image (same shape). `image` is not modified.

**Raises**

- ConfigurationError: `name` is not one of `effect_names()`.

### `effect_names`

```python
effect_names() -> tuple[str, ...]
```

All effect names, in display order. The first is `"none"`.

### `effect_label`

```python
effect_label(name: str) -> str
```

A human-readable label for an effect name, e.g. `"grayscale"` -> `"Black & white"`.

## Coordinates

Pixel coordinates have their origin at the top-left; `x_px = x_norm * width`.

### `normalized_to_pixel`

```python
normalized_to_pixel(point: Point, frame_size: FrameSize) -> Point
```

Convert a normalized `(x, y)` to pixel `(x, y)`.

### `pixel_to_normalized`

```python
pixel_to_normalized(point: Point, frame_size: FrameSize) -> Point
```

Convert a pixel `(x, y)` to normalized `(x, y)`.

### `mirror_normalized`

```python
mirror_normalized(point: Point) -> Point
```

Horizontally mirror a normalized point.

### `mirror_pixel`

```python
mirror_pixel(point: Point, frame_size: FrameSize) -> Point
```

Horizontally mirror a pixel point in a frame of `frame_size`.

### `is_in_frame`

```python
is_in_frame(normalized: Point) -> bool
```

True if a normalized point lies inside the image (edges included).

## Lower-level building blocks

The engine combines these; use them for custom pipelines.

### `MediaPipeHandDetector`

```python
MediaPipeHandDetector(config: DetectionConfig | None = None) -> None
```

Detect up to two hands with MediaPipe `HandLandmarker`.

**Example**

```python

with MediaPipeHandDetector(DetectionConfig()) as detector:
    detections = detector.detect(bgr_frame)
    for hand in detections:
        print(hand.label, hand.score, hand.landmarks[8])  # index fingertip
```

**Members**

- `config` (property)
- `is_open` (property)
- `model_path` (property) — Path of the loaded model, or `None` before `open()`.
- `open() -> None` — Load the model. Raises `ModelNotFoundError` if it cannot be found.
- `close() -> None` — Release MediaPipe resources. Safe to call more than once.
- `__enter__() -> MediaPipeHandDetector`
- `detect(frame: np.ndarray, timestamp_ms: int | None = None, color_order: ColorOrder = bgr) -> list[RawDetection]` — Detect hands in one frame.

### `HandDetector`

```python
HandDetector(*args, **kwargs)
```

What the rest of the engine needs from a detector (lets tests use a fake).

**Members**

- `open() -> None`
- `close() -> None`
- `is_open` (property)
- `detect(frame: np.ndarray, timestamp_ms: int | None = None, color_order: ColorOrder = bgr) -> list[RawDetection]`

### `RawDetection`

One hand as reported by the detector, before any processing.

**Attributes**

- label: handedness label from the model, `"Left"` or `"Right"`. Refers to the person's own hand for an un-mirrored image.
- score: handedness confidence, 0..1.
- landmarks: `(21, 3)` float32 array of normalized `x, y, z`. x and y are fractions of image width and height (origin top-left); z is relative depth with the wrist as origin.
- world_landmarks: `(21, 3)` float32 array in metres, origin at the hand's centre, or `None` if not provided.
- visibility: `(21,)` float32 array, or `None` if the model leaves it empty.
- presence: `(21,)` float32 array, or `None` if the model leaves it empty.

| Field | Type | Default |
|---|---|---|
| `label` | `str` | required |
| `score` | `float` | required |
| `landmarks` | `np.ndarray` | required |
| `world_landmarks` | `np.ndarray \| None` | required |
| `visibility` | `np.ndarray \| None` | required |
| `presence` | `np.ndarray \| None` | required |

### `resolve_model_path`

```python
resolve_model_path(model_path: str | os.PathLike[str] | None = None) -> Path
```

Find the model file.

Search order when `model_path` is `None`: `$HAND_TRACKING_MODEL`,
`./models/hand_landmarker.task`, then `<project>/models/hand_landmarker.task`
(only when running from this project's source checkout).

**Raises**

- ModelNotFoundError: no file found; the message lists every place tried.

### `LandmarkProcessor`

```python
LandmarkProcessor(input_is_mirrored: bool = False) -> None
```

Convert `RawDetection` objects into `Hand` objects.

**Args**

- input_is_mirrored: set `True` if the frames given to the detector were horizontally flipped (selfie view). Labels are then swapped so that `HandSide.LEFT` is still the user's real left hand. Coordinates are not changed; they always describe the frame as supplied.

**Members**

- `process(detections: Sequence, frame_size: FrameSize) -> list[Hand]` — Build one `Hand` per detection with a known label (others are skipped).
- `assign(hands: Sequence[Hand]) -> HandAssignment` — Pick at most one hand per side, preferring the higher handedness score.

### `HandAssignment`

At most one hand per side, plus any hand that could not be placed.

`unassigned` is non-empty only when the detector gave two hands the same
label in one frame. This module keeps the higher-scoring one; resolving the
other by motion continuity is the tracker's job (Phase 8).

| Field | Type | Default |
|---|---|---|
| `left` | `Hand \| None` | required |
| `right` | `Hand \| None` | required |
| `unassigned` | `tuple[Hand, ...]` | `()` |

### `HandTracker`

```python
HandTracker(config: SmoothingConfig | None = None) -> None
```

**Members**

- `config` (property)
- `update_config(config: SmoothingConfig) -> None` — Change settings live. Filters restart if the smoothing settings changed.
- `reset() -> None` — Forget all tracks (e.g. after switching camera).
- `update(hands: Sequence[Hand], timestamp_ms: int, frame_size: FrameSize) -> TrackerOutput`

### `TrackerOutput`

Hands after tracking. `raw_*` are the unsmoothed hands of this frame.

| Field | Type | Default |
|---|---|---|
| `left` | `Hand \| None` | required |
| `right` | `Hand \| None` | required |
| `raw_left` | `Hand \| None` | `None` |
| `raw_right` | `Hand \| None` | `None` |
| `recently_lost` | `frozenset` | `frozenset()` |

**Members**

- `hand(side: HandSide) -> Hand | None`

### `extract_fingertips`

```python
extract_fingertips(left: Hand | None, right: Hand | None) -> dict[FingertipId, Fingertip]
```

All 10 fingertips for a frame, in `FingertipId` order.

Every key is always present. Fingertips of a missing hand are `LOST`
with `None` coordinates.

### `select_points`

```python
select_points(fingertips: dict[FingertipId, Fingertip], selection: Sequence[FingertipId]) -> list[tuple[float, float] | None]
```

Pixel points of the selected fingertips, `None` where a fingertip is not valid.

This is the bridge from tracking to the hand-independent geometry module.

## Errors

Normal tracking events (lost hand, invalid quadrilateral) are never exceptions; they are reported in `FrameResult.status`.

### `HandTrackingError`

Subclass of `Exception`.

Base class for every error raised by this package.

### `ConfigurationError`

Subclass of `HandTrackingError, ValueError`.

A configuration value is invalid.

### `ModelNotFoundError`

Subclass of `HandTrackingError, FileNotFoundError`.

The hand landmark model file could not be found.

### `InvalidFrameError`

Subclass of `HandTrackingError, ValueError`.

A frame passed to the engine is empty or has the wrong shape or dtype.

### `EngineNotStartedError`

Subclass of `HandTrackingError, RuntimeError`.

The engine was used before `start()` was called.

### `CameraError`

Subclass of `HandTrackingError, RuntimeError`.

Base class for camera problems.

### `CameraOpenError`

Subclass of `CameraError`.

The camera could not be opened or did not deliver a first frame.

### `CameraDisconnectedError`

Subclass of `CameraError`.

An open camera stopped delivering frames.

## Model download

Module `hand_tracking.model_download` (command line: `python -m hand_tracking.model_download --help`).

### `hand_tracking.model_download.download_model`

```python
download_model(output: str | os.PathLike[str] | None = None, *, force: bool = False, show_progress: bool = False, url: str = https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task) -> Path
```

Make sure a verified model file exists at `output` and return its path.

Raises `RuntimeError` on a checksum mismatch and `OSError` (e.g.
`urllib.error.URLError`) on network problems.
