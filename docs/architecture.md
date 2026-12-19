# Architecture — Hand Tracking & Quadrilateral Selection Engine

Status: **Phase 4 design, approved by the user.** Nothing here is implemented yet. Signatures are
the intended design; small details may change during implementation, and any change to the
public API will be raised with the user first.

MediaPipe facts used below were checked against the installed MediaPipe 1.4.0 on 2026-12-17:
`NormalizedLandmark` fields `x, y, z, visibility, presence, name`; `Category` fields
`index, score, display_name, category_name`; `HandLandmarkerOptions` fields `base_options,
running_mode, num_hands, min_hand_detection_confidence, min_hand_presence_confidence,
min_tracking_confidence, result_callback`; `BaseOptions` fields include `delegate`
(`DEFAULT, CPU, GPU, NPU`) and `cpu_num_threads`; `detect_for_video(image, timestamp_ms)`.
MediaPipe 1.4.0 has no `HandLandmark` enum, so this project defines its own landmark names.

---

## 1. Goals that drive the design

1. **Reusable core.** Another Python program can `import hand_tracking` and use it with its own
   frames, without the demo, without PySide6, and without a webcam.
2. **Independent geometry.** The quadrilateral and selection code accepts *any* four points.
   It knows nothing about hands or MediaPipe.
3. **Pay only for what you use.** Masks, cut-outs and perspective warps are switched off unless
   requested.
4. **Honest state.** Missing or stale data is reported as missing — never silently reused.
5. **Testable without hardware.** Every layer above the MediaPipe wrapper can be tested with
   synthetic data.

## 2. Package layout

```
AI hand tracking/
├── pyproject.toml              # package metadata; extras: [demo], [dev]
├── requirements.txt / requirements-lock.txt
├── models/hand_landmarker.task # downloaded, not committed
├── scripts/
│   ├── check_environment.py
│   ├── check_camera.py
│   └── download_model.py       # NEW: download + SHA-256 check
├── src/hand_tracking/
│   ├── __init__.py             # public API re-exports
│   ├── core/
│   │   ├── models.py           # all result data classes and enums
│   │   ├── configuration.py    # all config data classes + validation
│   │   ├── coordinates.py      # NEW: normalized <-> pixel, mirroring helpers
│   │   ├── timing.py           # NEW: per-stage timers, FPS meter
│   │   ├── exceptions.py       # NEW: error types
│   │   └── engine.py           # HandTrackingEngine (composition only)
│   ├── camera/
│   │   └── camera_manager.py   # discovery, open/close, read, reconnect
│   ├── detection/
│   │   ├── hand_detector.py    # ONLY file importing mediapipe
│   │   ├── landmark_processor.py
│   │   └── fingertip_extractor.py
│   ├── tracking/
│   │   ├── smoothing.py        # OneEuro, EMA, pass-through filters
│   │   ├── tracker.py          # identity, hold/loss handling, filter per landmark
│   │   └── tracking_state.py   # state evaluation
│   ├── geometry/
│   │   ├── quadrilateral.py    # vertex ordering, build_quadrilateral()
│   │   ├── polygon_validation.py
│   │   └── perspective_transform.py
│   ├── selection/
│   │   ├── selection_mask.py
│   │   └── region_extractor.py
│   └── visualization/
│       └── renderer.py         # layered drawing; never draws on the input frame
├── demo/
│   ├── main.py                 # entry point
│   ├── interface.py            # PySide6 window and controls
│   └── worker.py               # NEW: background thread (camera + engine)
├── tests/                      # as specified, plus fakes.py (synthetic detector)
├── examples/                   # five standalone scripts
└── docs/                       # architecture.md, api_reference.md, integration_guide.md
```

**Changes from the suggested structure, and why:**

| Change | Reason |
|---|---|
| `core/coordinates.py` | Coordinate conversion is used by detection, tracking, geometry and rendering; one tested place avoids four slightly different copies. |
| `core/timing.py` | Per-stage performance metrics are a requirement; a shared timer keeps measurement consistent. |
| `core/exceptions.py` | Callers need specific error types (missing model, camera failure, bad frame). |
| `demo/worker.py` | Camera reading and tracking must run off the GUI thread, or the window freezes. |
| `scripts/download_model.py` | The model is not committed; a script with a checksum makes setup repeatable. |
| `tests/fakes.py` | A fake detector feeds synthetic hands into the pipeline so tracking tests need no webcam or model. |
| Model downloaded, not committed | Keeps the git repository small; the 7.8 MB file is reproducible from its URL and SHA-256. |

## 3. Dependency rules

```
               ┌──────────── demo (PySide6) ────────────┐
               │                                         │
        visualization ──────────────┐                    │
               │                    │                    │
             core.engine ───────────┼────────────────────┘
       ┌──────┬──┴─────┬──────────┐ │
  camera  detection  tracking  geometry ── selection
   (cv2)  (mediapipe)  (numpy)  (numpy, cv2)  (numpy, cv2)
       └──────┴────────┴──────────┴─┴── core.models / configuration / coordinates
```

- `core.models`, `core.configuration`, `core.coordinates` depend only on the standard library
  and NumPy. Everything may import them.
- **Only `detection/hand_detector.py` imports `mediapipe`.** Swapping trackers later means
  replacing one file.
- `geometry` and `selection` never import `detection`, `tracking` or `camera`. They take plain
  points and images.
- `camera` never imports `detection` or `tracking`.
- `core.engine` is the only module that wires the pieces together.
- No package module imports PySide6. Only `demo/` does.

## 4. Data flow for one frame

```
frame (BGR uint8, H×W×3, never modified)
  │
  ├─► HandDetector.detect(frame, timestamp_ms) ─► RawDetection list   [detection_ms]
  │       (copies to RGB, wraps as mp.Image, calls detect_for_video)
  ├─► LandmarkProcessor ─► Hand objects (21 named landmarks, normalized + pixel) [landmark_ms]
  ├─► HandTracker ─► stable LEFT / RIGHT identities, smoothing, hold/loss       [smoothing_ms]
  ├─► FingertipExtractor ─► 10 Fingertip objects (valid or not)                [fingertip_ms]
  ├─► (if enabled) build_quadrilateral(4 selected points) ─► Quadrilateral     [quadrilateral_ms]
  ├─► (if enabled and quad valid) create_mask / extract_region / warp          [mask_ms, extraction_ms, perspective_ms]
  └─► evaluate tracking state ─► FrameResult (+ Timings)
```

Rendering is **not** part of `process_frame`. The caller (demo or another app) calls
`Renderer.render(frame, result)` only if it wants drawings; the renderer returns a new image.

## 5. Conventions

### 5.1 Input frames
- Default: OpenCV convention, **BGR**, `uint8`, shape `(H, W, 3)`. `EngineConfig.color_order`
  may be set to `"rgb"` for applications that already hold RGB images.
- The engine never writes to the input array. The RGB conversion creates a new buffer.
- Frames of any size are accepted; size may change between frames.
- Invalid input (wrong dtype, wrong shape, empty) raises `InvalidFrameError`.

### 5.2 Coordinates
| Representation | Origin | Axes | Range | Type |
|---|---|---|---|---|
| Normalized | top-left of the processed frame | x → right, y → down | nominally [0, 1]; can be slightly outside when a point is predicted beyond the edge | float |
| Pixel | top-left of the processed frame | x → right, y → down | `x_px = x_norm × W`, `y_px = y_norm × H` | float (rounded only when drawing) |
| z | wrist (landmark 0) | smaller = closer to the camera | roughly the same scale as x; **not metric**, unreliable for absolute depth | float |

- "Processed frame" means the exact array passed to `process_frame`. All coordinates in a
  `FrameResult` refer to that array and its `frame_size`.
- Points outside [0, 1] are kept (not clamped) and flagged `in_frame=False`, so geometry can
  report "out of bounds" instead of silently moving a corner.
- `hand_world_landmarks` (metres, origin at the hand's centre) are exposed as optional extra
  data; nothing in the engine depends on them.

### 5.3 Handedness and mirroring
- MediaPipe docs: labels describe **the person's own hands**, and a horizontally mirrored
  input swaps them.
- Rule: **`LEFT` always means the user's real left hand.**
- `EngineConfig.input_is_mirrored` (default `False`). If an application passes selfie-style
  mirrored frames, set it to `True` and the engine swaps the labels back. Coordinates are
  never flipped by the engine; they always refer to the frame as supplied.
- The demo passes the *un-mirrored* camera frame to the engine and mirrors only the display.
  `Renderer` has a `mirror_display` option that flips the image and maps `x → W − x` so
  drawings line up and text is still readable.
- MediaPipe can briefly mislabel a hand or label both hands the same. The tracker fixes this
  (Section 7.2). This must be checked against real hands in Phase 6.

## 6. Data models (`core/models.py`)

All result types are **immutable** (`@dataclass(frozen=True, slots=True)`), so a result can be
passed to another thread safely. Image fields are NumPy arrays owned by the result.

### 6.1 Enums
```python
class HandSide(Enum):        LEFT, RIGHT
class Finger(Enum):          THUMB, INDEX, MIDDLE, RING, PINKY
class LandmarkName(IntEnum): WRIST=0, THUMB_CMC=1, THUMB_MCP=2, THUMB_IP=3, THUMB_TIP=4,
                             INDEX_MCP=5, INDEX_PIP=6, INDEX_DIP=7, INDEX_TIP=8,
                             MIDDLE_MCP=9 ... MIDDLE_TIP=12, RING_MCP=13 ... RING_TIP=16,
                             PINKY_MCP=17 ... PINKY_TIP=20
class FingertipId(Enum):     LEFT_THUMB, LEFT_INDEX, LEFT_MIDDLE, LEFT_RING, LEFT_PINKY,
                             RIGHT_THUMB, ..., RIGHT_PINKY
                             # .side -> HandSide, .finger -> Finger, .landmark_id -> 4/8/12/16/20
class PointStatus(Enum):     FRESH   # measured in this frame
                             HELD    # not seen this frame; last value kept within hold window
                             LOST    # not available; coordinates must not be used
class TrackingState(Enum):   INITIALIZING, NO_HANDS, ONE_HAND_DETECTED, BOTH_HANDS_DETECTED,
                             FINGERTIPS_AVAILABLE, QUADRILATERAL_VALID,
                             QUADRILATERAL_INVALID, TRACKING_LOST
class QuadIssue(Enum):       MISSING_POINTS, DUPLICATE_POINTS, COLLINEAR, SELF_INTERSECTING,
                             NON_CONVEX, TOO_SMALL, OUT_OF_BOUNDS
```

### 6.2 Point types
```python
Point = tuple[float, float]                 # plain (x, y) pixel point used by geometry

@dataclass(frozen=True)
class Landmark:
    id: int                  # 0..20
    name: LandmarkName
    normalized: Point        # (x, y) in [0, 1] nominally
    pixel: Point             # (x, y) in pixels of the processed frame
    z: float                 # relative depth, see 5.2
    in_frame: bool
    visibility: float | None # MediaPipe 1.4.0 does not fill these (verified Phase 6): always None
    presence: float | None

@dataclass(frozen=True)
class Fingertip:
    id: FingertipId          # e.g. FingertipId.LEFT_INDEX
    side: HandSide
    finger: Finger
    landmark_id: int         # 4, 8, 12, 16 or 20
    normalized: Point | None # None when status is LOST
    pixel: Point | None
    z: float | None
    in_frame: bool | None    # added in Phase 7 (needed for out-of-bounds checks)
    status: PointStatus
    confidence: float | None # hand-level score (MediaPipe gives no per-point score)
    @property
    def valid(self) -> bool: ...   # FRESH or HELD
```

### 6.3 Hand
```python
@dataclass(frozen=True)
class Hand:
    side: HandSide
    handedness_score: float          # MediaPipe Category.score
    status: PointStatus              # FRESH / HELD
    frames_since_seen: int
    landmarks: tuple[Landmark, ...]  # always 21, index == landmark id
    fingertips: tuple[Fingertip, ...]  # 5, thumb to pinky (stored, built by fingertip_extractor)
    frame_size: tuple[int, int]      # (width, height) the coordinates refer to
    world_landmarks: np.ndarray | None  # read-only (21, 3), metres
    bounding_box: tuple[int, int, int, int]  # x, y, w, h in pixels, clipped to frame
    raw_label: str                   # detector label before mirroring correction

    # convenient access
    thumb_tip / index_tip / middle_tip / ring_tip / pinky_tip -> Fingertip
    fingertips -> tuple[Fingertip, ...]          # 5, thumb to pinky
    landmark(name: LandmarkName | int) -> Landmark
    fingertip(finger: Finger) -> Fingertip
```

### 6.4 Quadrilateral and selection
```python
@dataclass(frozen=True)
class Quadrilateral:
    vertices: np.ndarray | None      # (4, 2) float64, read-only, ordered clockwise from top-left, pixels
    source_order: tuple[int, ...]    # which input point became each vertex
    valid: bool
    issues: tuple[QuadIssue, ...]    # empty when valid
    area: float                      # pixels²
    is_convex: bool
    input_crossed: bool              # True if connecting inputs in given order would cross
    bounding_rect: tuple[int, int, int, int] | None   # x, y, w, h, clipped to frame

@dataclass(frozen=True)
class Selection:
    mask: np.ndarray | None          # (H, W) uint8, 255 inside, 0 outside — full frame size
    region_bgra: np.ndarray | None   # cropped to bounding_rect, alpha 0 outside the quad
    bounding_rect: tuple[int, int, int, int]
    warped: np.ndarray | None        # perspective-corrected rectangle, only when requested
    warp_matrix: np.ndarray | None   # 3x3, frame coords -> warped coords (added in Phase 10)
```
All arrays are new buffers and read-only.

### 6.5 Frame result
```python
@dataclass(frozen=True)
class TrackingStatus:
    state: TrackingState             # single "headline" state, see Section 8
    hands_detected: int              # 0, 1 or 2 (FRESH only)
    left_available: bool
    right_available: bool
    all_landmarks_available: bool    # 21 landmarks for every available hand
    fingertips_available: frozenset[FingertipId]
    selected_fingertips_available: bool
    quadrilateral_valid: bool
    message: str                     # human-readable, e.g. "Right index fingertip lost"

@dataclass(frozen=True)
class Timings:                       # milliseconds; None when the stage did not run
    capture_ms, detection_ms, landmark_ms, smoothing_ms, fingertip_ms,
    quadrilateral_ms, mask_ms, extraction_ms, perspective_ms, total_ms
    fps: float                       # rolling average over recent frames

@dataclass(frozen=True)
class FrameResult:
    frame_index: int
    timestamp_ms: int
    frame_size: tuple[int, int]      # (width, height) of the processed frame
    left_hand: Hand | None
    right_hand: Hand | None
    fingertips: Mapping[FingertipId, Fingertip]   # always all 10 keys; invalid ones flagged
    status: TrackingStatus
    quadrilateral: Quadrilateral | None           # None when disabled
    selection: Selection | None                   # None when disabled or quad invalid
    timings: Timings

    # shortcuts
    hands -> tuple[Hand, ...]
    quadrilateral_valid -> bool
    fingertip(id: FingertipId) -> Fingertip
```

## 7. Component responsibilities

### 7.1 Detection
- **`HandDetector`** (protocol + MediaPipe implementation): loads the model, converts the frame
  to an `mp.Image`, calls `detect_for_video` (or `detect` in image mode), returns
  `RawDetection(side_label, score, landmarks_norm (21×3), world (21×3) | None)`. It is the
  only place that knows MediaPipe exists. Timestamps passed to MediaPipe are forced to be
  strictly increasing.
- **`LandmarkProcessor`**: converts raw arrays into `Landmark` objects, computes pixel
  coordinates and `in_frame`, applies the `input_is_mirrored` label swap. `assign()` keeps at
  most one hand per side (higher score wins) and returns any duplicate in
  `HandAssignment.unassigned` for the tracker to resolve. `build_hand()` is shared with the
  tracker so smoothed hands have the same structure.
- **`FingertipExtractor`** (functions, not a class): `fingertips_from_landmarks()` picks
  landmarks 4, 8, 12, 16, 20; `extract_fingertips(left, right)` builds all 10 (missing hands
  give `LOST` fingertips with `None` coordinates); `select_points(fingertips, selection)`
  returns the pixel points (or `None`) handed to the geometry module.
- `hand_detector` is imported lazily (by `hand_tracking` and `hand_tracking.detection`), so
  `import hand_tracking` does not load MediaPipe until detection is used.

### 7.2 Tracking (`tracking/`)
- **Identity:** each detection is matched to a `LEFT` or `RIGHT` track. Normally the
  MediaPipe label decides. If both detections carry the same label, or a label flips while the
  hand barely moved, the tracker uses the label score and the distance to each track's last
  wrist position. A label change must persist for `handedness_switch_frames` (default 3)
  before it is accepted. Two hands with *different* labels are always assigned by label
  (Phase 6 live tests showed labels stay correct when wrists cross). A wrist jump larger
  than `jump_reset_distance` restarts the filter so the output never slides across the frame.
- **Hold and loss:** when a hand disappears, its last values are kept and marked `HELD` for at
  most `hold_frames` (default 3) **and** `hold_ms` (default 150 ms). After that it becomes
  `LOST`: coordinates become `None` and its filters reset, so stale points are never reused
  indefinitely. When the hand reappears it is `FRESH` immediately.
- **Smoothing (`smoothing.py`):** one filter per landmark coordinate, chosen by config:
  - `"one_euro"` (default) — adaptive: strong smoothing when still, light when moving fast.
    Parameters `min_cutoff` (default 0.5 Hz), `beta` (default 40 — speed is in frame-widths
    per second), `d_cutoff` (1.0 Hz). Defaults chosen in Phase 8 from a recorded session on
    this Mac's camera (see PROJECT_STATE.md).
    Uses real timestamps, so it behaves the same at 15 or 30 FPS.
  - `"ema"` — simple exponential moving average, parameter `alpha`.
  - `"none"` — pass-through.
  Defaults are starting points; they will be tuned with your camera in Phase 8 and the
  final values recorded. Filters run on normalized coordinates and z, then pixels are
  recomputed. Raw (unsmoothed) values stay available via `EngineConfig.keep_raw`.

### 7.3 Geometry (`geometry/`) — usable on its own
```python
build_quadrilateral(points: Sequence[Point | None], frame_size: tuple[int, int] | None = None,
                    config: QuadrilateralConfig = QuadrilateralConfig()) -> Quadrilateral
order_vertices(points) -> (ordered (4,2) array, source_order)
```
- **Ordering (changed in Phase 9):** four points can be joined in only three distinct
  cycles; the one that does not cross itself and has the largest area is chosen (for a
  convex set exactly one does not cross). It is turned clockwise on screen and rotated to
  start at the vertex nearest the top-left. This replaces the planned "sort by angle around
  the centroid", which is not guaranteed to give a simple polygon when one point lies
  inside the triangle of the others. It never depends on detection order, so crossed hands
  still give a correct outline.
- **Validation (in order):** any point missing → `MISSING_POINTS`; any two points closer than
  `min_vertex_distance_px` → `DUPLICATE_POINTS`; three points nearly on a line (tested by
  smallest distance from a point to the line through two others, below
  `collinear_tolerance_px`) → `COLLINEAR`; edges of the ordered polygon cross →
  `SELF_INTERSECTING` (should not happen after ordering; checked as a safety net); a point
  inside the triangle of the other three → `NON_CONVEX`; area below `min_area_px` or
  `min_area_fraction` of the frame → `TOO_SMALL`; vertex outside the frame (when
  `frame_size` is given) → `OUT_OF_BOUNDS`.
- `QuadrilateralConfig.allow_non_convex` (default `False`) and
  `QuadrilateralConfig.allow_out_of_bounds` (default `False`, clip instead) decide whether
  those issues make the quad invalid.
- Pure NumPy; no OpenCV needed for building or validating.

### 7.4 Selection (`selection/`, `geometry/perspective_transform.py`) — usable on its own
```python
create_mask(frame_size, vertices) -> np.ndarray                       # exact pixel-centre fill (NumPy)
extract_region(frame, vertices) -> (region_bgra, bounding_rect)
warp_to_rectangle(frame, vertices, output_size=None, *, max_side=2048) -> (warped, matrix)
make_selection(frame, quadrilateral, selection_config) -> Selection | None
```
- **Changed in Phase 10:** the mask is not drawn with `cv2.fillPoly`. Measured: fillPoly also
  fills every pixel the outline touches (a 200x200 px square gave 40,401 pixels instead of
  40,000). The mask uses a pixel-centre rule instead (pixel inside when its centre is inside;
  shared edges never claim the same pixel twice), implemented as a vectorised NumPy scanline
  fill; checked pixel-for-pixel against a brute-force reference.
- `warp_to_rectangle` also returns the 3x3 matrix (frame -> output coordinates) so callers
  can map points either way. It converts between the project's pixel convention and
  OpenCV's (integer = pixel centre), so an axis-aligned rectangle warps to an exact copy.
- `validate_frame` moved to `core/frames.py` so selection does not import MediaPipe
  (still importable from `detection.hand_detector`).
- All functions return new arrays; the input frame is never modified.
- `extract_region` crops to the bounding rectangle and adds an alpha channel (0 outside the
  quad). The full-frame mask stays aligned with the original frame, so
  `mask[y, x]` matches `frame[y, x]` exactly.
- `warp_to_rectangle` output size defaults to the average lengths of opposite edges
  (keeps a natural aspect ratio). Vertices are mapped top-left, top-right, bottom-right,
  bottom-left.

### 7.5 Tracking state (`tracking/tracking_state.py`)
Computed fresh every frame from the facts in `TrackingStatus` (Section 8).

### 7.6 Camera (`camera/camera_manager.py`)
```python
list_cameras(max_index=4) -> list[CameraInfo]        # index, opens?, default resolution
CameraManager(CameraConfig(index=0, width=1280, height=720, fps=None, backend="avfoundation"))
    .open()  .close()  .is_open  .read() -> CameraFrame(image, timestamp_ms, capture_ms)
    .actual_resolution
    context manager support
```
- `read()` raises `CameraDisconnectedError` after `max_consecutive_failures` failed reads.
  `reconnect()` tries to reopen.
- Optional `processing_fps` limit lives in the engine's stream helper, not in the camera.
- OpenCV gives no camera names on macOS, so cameras are identified by index. This is a
  known limitation.

### 7.7 Visualization (`visualization/renderer.py`)
```python
Renderer(RenderConfig(...)).render(frame, result) -> np.ndarray   # new image
```
Layers, each switchable in `RenderConfig`: `landmarks`, `connections`, `fingertips`,
`fingertip_labels`, `coordinates`, `quadrilateral_outline`, `quadrilateral_fill`
(alpha), `status_text`, `performance`. Colours: left and right hands each have one colour;
invalid quad drawn dashed in red with the issue text, never filled. Option
`mirror_display`.

**As implemented in Phase 12:** `RenderConfig` lives in `visualization/renderer.py` (drawing
is not an engine setting); also `color_order` ("bgr"/"rgb"), colours, `line_thickness`,
`font_scale`; `Renderer.update_config(**changes)`; HELD hands are drawn dimmed;
`mirror_display` defaults to `False` in the package (the demo turns it on).

**Demo (`demo/`):** `worker.py` runs camera → engine → renderer in a `QThread`. The GUI
never touches the engine: it queues requests (config, render, camera switch, reset) that
the worker applies between frames. A rendered frame is sent only after the GUI has shown
the previous one, so a slow GUI drops display frames, never tracking frames. Errors
(missing model, camera open failure, disconnect) are reported as messages, not crashes;
a disconnect triggers one `reconnect()`. `interface.py` is the window (controls for camera,
fingertips, smoothing, selection outputs, display layers; cut-out and perspective
previews oriented like the main view; saving to `data/exports/`, git-ignored).

## 8. Tracking state rules

Several facts can be true at once (e.g. both hands *and* a valid quad), so the result holds
both the individual flags and one headline `state`, chosen as the highest that applies:

| Order | State | Condition |
|---|---|---|
| 1 | `INITIALIZING` | engine started, no frame processed yet |
| 2 | `TRACKING_LOST` | a hand was being tracked and is now `HELD` or just became `LOST` (shown for the hold window plus `lost_display_ms`) |
| 3 | `QUADRILATERAL_VALID` | quad enabled, 4 selected fingertips valid, quad valid |
| 4 | `QUADRILATERAL_INVALID` | quad enabled, 4 selected fingertips valid, quad invalid (`issues` says why) |
| 5 | `FINGERTIPS_AVAILABLE` | the selected four fingertips are all valid (quad disabled) |
| 6 | `BOTH_HANDS_DETECTED` | two hands, but selected fingertips not all valid |
| 7 | `ONE_HAND_DETECTED` | one hand |
| 8 | `NO_HANDS` | no hands and nothing recently lost |

Applications that care about details read the flags (`left_available`,
`fingertips_available`, `quadrilateral_valid`, …) rather than the headline state.

## 9. Configuration (`core/configuration.py`)

```python
@dataclass
class DetectionConfig:
    model_path: str | Path | None = None    # None → search ./models, then $HAND_TRACKING_MODEL
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    running_mode: Literal["video", "image"] = "video"
    delegate: Literal["cpu", "gpu"] = "cpu"  # GPU on macOS untested; Phase 13
    cpu_num_threads: int | None = None

@dataclass
class SmoothingConfig:
    method: Literal["one_euro", "ema", "none"] = "one_euro"
    min_cutoff: float = 0.5; beta: float = 40.0; d_cutoff: float = 1.0; alpha: float = 0.5
    hold_frames: int = 3; hold_ms: float = 150.0; lost_display_ms: float = 500.0
    handedness_switch_frames: int = 3; max_switch_distance: float = 0.15
    jump_reset_distance: float = 0.25

@dataclass
class QuadrilateralConfig:
    enabled: bool = True
    fingertips: tuple[FingertipId, FingertipId, FingertipId, FingertipId] = (
        FingertipId.LEFT_THUMB, FingertipId.LEFT_INDEX,
        FingertipId.RIGHT_THUMB, FingertipId.RIGHT_INDEX)
    min_area_px: float = 400.0; min_area_fraction: float = 0.0
    min_vertex_distance_px: float = 5.0; collinear_tolerance_px: float = 3.0
    allow_non_convex: bool = False; allow_out_of_bounds: bool = False

@dataclass
class SelectionConfig:
    mask: bool = False; extract_region: bool = False
    perspective: bool = False; perspective_size: tuple[int, int] | None = None
    perspective_max_side: int = 2048

@dataclass
class EngineConfig:
    detection, smoothing, quadrilateral, selection   # the four above
    color_order: Literal["bgr", "rgb"] = "bgr"
    input_is_mirrored: bool = False
    keep_raw: bool = False
```

The default four fingertips live only in `QuadrilateralConfig`, not in detection code.
All configs are validated on creation (ranges, four distinct fingertips) and raise
`ConfigurationError` with a clear message.

## 10. Public API (`hand_tracking/__init__.py`)

```python
from hand_tracking import (
    HandTrackingEngine, EngineConfig, DetectionConfig, SmoothingConfig,
    QuadrilateralConfig, SelectionConfig,
    CameraManager, CameraConfig, list_cameras,
    Renderer, RenderConfig,
    FrameResult, Hand, Landmark, Fingertip, Quadrilateral, Selection,
    HandSide, Finger, FingertipId, LandmarkName, TrackingState, PointStatus, QuadIssue,
    build_quadrilateral, create_mask, extract_region, warp_to_rectangle,
    HandTrackingError, ModelNotFoundError, CameraError, InvalidFrameError, ConfigurationError,
)
```

### 10.1 Engine
```python
class HandTrackingEngine:
    def __init__(self, config: EngineConfig | None = None): ...
    def start(self) -> None          # loads the model (raises ModelNotFoundError)
    def stop(self) -> None           # releases MediaPipe resources
    def __enter__ / __exit__         # start/stop
    def process_frame(self, frame: np.ndarray, timestamp_ms: int | None = None) -> FrameResult
    def update_config(self, *, smoothing=None, quadrilateral=None, selection=None) -> None
        # live changes without reloading the model; detection changes need restart()
    def reset(self) -> None          # forget tracks and filters
    def stream(self, camera: CameraManager, max_fps: float | None = None) -> Iterator[tuple[np.ndarray, FrameResult]]
        # convenience loop: read → process → yield; fills Timings.capture_ms
```
`process_frame` is synchronous: the result describes exactly the frame passed in. One engine
is used from one thread at a time (MediaPipe VIDEO mode needs ordered timestamps); the demo
runs it inside its worker thread.

**As implemented in Phase 11 (additions to the design):**
- `HandTrackingEngine(config=None, *, detector=None)` — `detector` accepts any object
  following the `HandDetector` protocol (tests use a scripted fake; another hand model can be
  plugged in). MediaPipe is imported only in `start()`.
- `restart(detection=None)` reloads the detector, optionally with a new `DetectionConfig`.
- `status()` returns `INITIALIZING` until the first frame; `last_result`, `frames_processed`,
  `is_running`.
- A second thread calling `process_frame` while a call is running gets a
  `HandTrackingError` instead of corrupting tracker state.
- Timestamps that do not increase are bumped to previous + 1 (same rule as the detector);
  a non-numeric timestamp raises `InvalidFrameError`.
- If the frame size changes, the tracker is reset (old pixel tracks would jump).
- Mask, cut-out and perspective are timed separately; `Timings.fps` is the engine's
  processing rate (wall clock, last 30 frames); `capture_ms` is filled only by `stream()`.
- `FrameResult` also has `hand(side)` and, with `keep_raw=True`, `raw_left_hand` /
  `raw_right_hand`. `fingertips` is a read-only mapping.
- `Renderer` (section 7.7) is built with the demo in Phase 12.

### 10.2 Typical uses
```python
# A. Only fingertip coordinates, frames from your own app
config = EngineConfig(quadrilateral=QuadrilateralConfig(enabled=False))
with HandTrackingEngine(config) as engine:
    result = engine.process_frame(my_frame)
    if result.left_hand:
        print(result.left_hand.index_tip.pixel)

# B. Webcam, quad from both middle fingertips, with cut-out and perspective
config = EngineConfig(
    quadrilateral=QuadrilateralConfig(fingertips=(FingertipId.LEFT_THUMB, FingertipId.LEFT_MIDDLE,
                                                  FingertipId.RIGHT_THUMB, FingertipId.RIGHT_MIDDLE)),
    selection=SelectionConfig(mask=True, extract_region=True, perspective=True))
with HandTrackingEngine(config) as engine, CameraManager(CameraConfig(index=0)) as camera:
    for frame, result in engine.stream(camera):
        if result.quadrilateral_valid:
            cutout = result.selection.region_bgra
            flat = result.selection.warped

# C. Geometry only — no camera, no MediaPipe
quad = build_quadrilateral([(100, 80), (400, 90), (90, 300), (410, 320)], frame_size=(640, 480))
if quad.valid:
    flat = warp_to_rectangle(image, quad.vertices)
```

## 11. Errors
| Exception | Raised when |
|---|---|
| `HandTrackingError` | base class for everything below |
| `ModelNotFoundError` | model file missing; message includes the download command |
| `ConfigurationError` | invalid config values |
| `InvalidFrameError` | frame is empty, wrong dtype or wrong shape |
| `CameraError` → `CameraOpenError`, `CameraDisconnectedError` | camera problems |
| `EngineNotStartedError` | `process_frame` before `start()` |

Problems that are *normal during tracking* (lost hand, invalid quad) are **never** exceptions;
they are reported in `FrameResult.status`.

## 12. Performance plan
- Expensive optional stages (mask, extraction, perspective) are off by default and run only
  when the quad is valid.
- The renderer is outside `process_frame`, so headless users pay nothing for drawing.
- Every stage is timed with `time.perf_counter()`; `Timings` carries the results. Phase 13
  measures real numbers on this Mac at 640×480, 960×540 and 1280×720 and compares CPU with
  the GPU delegate. No figures are claimed before then.

### 12.1 Phase 13 measurements and changes (this Mac, Apple M5)
- Detection dominates (about 10 ms with real hands, Phase 11). On no-hand frames MediaPipe's
  default CPU setting behaves like 1 thread (9.5 ms); 4 threads measured 5.3 ms at every
  resolution; 6 and 8 threads were slower than 4. Resolution barely changes CPU detection
  (MediaPipe resizes internally). The GPU (Metal) delegate works but is not faster: 5.4 ms
  at 640x480 rising to 16.7 ms at 1920x1080 (frame upload cost). With-hands numbers come
  from `scripts/benchmark.py --source camera`; live with real hands
  (1280x720): MediaPipe default 10.1 ms detection, 4 threads 7.2 ms, GPU 14.8 ms, so
  `DetectionConfig.cpu_num_threads` now defaults to 4 (or the core count if smaller);
  `None` keeps MediaPipe's own choice.
- Selection optimized without changing any output pixel: mask fill restricted to covered
  columns and per-pair span tests instead of a cumulative sum (2.6 → 1.3 ms in isolation,
  0.57 ms in the Phase 10 benchmark); cut-out uses `cv2.bitwise_and` + `cv2.merge` instead
  of boolean indexing; `extract_region(frame, vertices, mask=None)` reuses an already
  computed mask (the engine passes it). Phase 10 benchmark, all three outputs: 3.40 → 0.85 ms.

## 13. Testing approach
- `tests/fakes.py` provides a `FakeHandDetector` returning scripted `RawDetection`s, so these
  run without a webcam or model: both hands, one hand, none, handedness flips, loss and
  recovery, hold window expiry, state transitions.
- Geometry and selection tests use synthetic points and synthetic images (e.g. a gradient
  image, so moved pixels are detectable).
- A small number of integration tests load the real model on synthetic images; tests that
  need a real hand are marked `@pytest.mark.camera` and run manually.

## 14. Packaging
- `pyproject.toml`, `src/` layout, build backend `setuptools`.
- Core dependencies: `mediapipe`, `opencv-contrib-python`, `numpy`.
  Extras: `demo` → `PySide6`; `dev` → `pytest`.
- Development install: `.venv/bin/python -m pip install -e ".[demo,dev]"`.
- Another project installs it with `pip install -e /path/to/this/folder` (or a built wheel)
  and imports `hand_tracking`.
- `requires-python = ">=3.10"`; tested on 3.14 only.

## 15. Known limitations (design stage)
- Left/right correctness depends on MediaPipe's handedness model; Section 7.2 reduces label
  flicker but cannot fix a consistently wrong label (e.g. unusual poses, gloves).
- z is relative and approximate.
- MediaPipe gives a score per hand, not per landmark; fingertip confidence is the hand score.
  `visibility` / `presence` are not filled by MediaPipe 1.4.0 (verified Phase 6).
- Camera names are not available through OpenCV on macOS; cameras are chosen by index.
- GPU delegate behaviour on macOS from Python is untested.
