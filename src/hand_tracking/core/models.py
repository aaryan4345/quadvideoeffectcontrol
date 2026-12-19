"""Result data types shared across the engine.

All result classes are immutable (frozen dataclasses; NumPy arrays inside are
made read-only) so a result can safely be handed to another thread.

Further types (tracking state, quadrilateral, selection, frame result) are
added in later phases.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np

from hand_tracking.core.coordinates import FrameSize, Point


class HandSide(Enum):
    """The person's own hand: LEFT is always the user's real left hand."""

    LEFT = "left"
    RIGHT = "right"

    @property
    def other(self) -> "HandSide":
        return HandSide.RIGHT if self is HandSide.LEFT else HandSide.LEFT


class Finger(Enum):
    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    RING = "ring"
    PINKY = "pinky"

    @property
    def tip_landmark_id(self) -> int:
        return _TIP_IDS[self]


class LandmarkName(IntEnum):
    """The 21 hand landmarks; the value is the landmark id (MediaPipe numbering)."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


_TIP_IDS = {
    Finger.THUMB: LandmarkName.THUMB_TIP,
    Finger.INDEX: LandmarkName.INDEX_TIP,
    Finger.MIDDLE: LandmarkName.MIDDLE_TIP,
    Finger.RING: LandmarkName.RING_TIP,
    Finger.PINKY: LandmarkName.PINKY_TIP,
}
NUM_LANDMARKS = 21
FINGERTIP_LANDMARK_IDS = tuple(int(v) for v in _TIP_IDS.values())  # (4, 8, 12, 16, 20)


class FingertipId(Enum):
    """One of the 10 fingertips, e.g. ``FingertipId.LEFT_INDEX``."""

    LEFT_THUMB = (HandSide.LEFT, Finger.THUMB)
    LEFT_INDEX = (HandSide.LEFT, Finger.INDEX)
    LEFT_MIDDLE = (HandSide.LEFT, Finger.MIDDLE)
    LEFT_RING = (HandSide.LEFT, Finger.RING)
    LEFT_PINKY = (HandSide.LEFT, Finger.PINKY)
    RIGHT_THUMB = (HandSide.RIGHT, Finger.THUMB)
    RIGHT_INDEX = (HandSide.RIGHT, Finger.INDEX)
    RIGHT_MIDDLE = (HandSide.RIGHT, Finger.MIDDLE)
    RIGHT_RING = (HandSide.RIGHT, Finger.RING)
    RIGHT_PINKY = (HandSide.RIGHT, Finger.PINKY)

    @property
    def side(self) -> HandSide:
        return self.value[0]

    @property
    def finger(self) -> Finger:
        return self.value[1]

    @property
    def landmark_id(self) -> int:
        return int(self.finger.tip_landmark_id)

    @classmethod
    def of(cls, side: HandSide, finger: Finger) -> "FingertipId":
        return cls((side, finger))


class PointStatus(Enum):
    """How current a hand or point is."""

    FRESH = "fresh"  # measured in this frame
    HELD = "held"    # not seen this frame; last value kept within the hold window
    LOST = "lost"    # not available; coordinates are None


def readonly(array: np.ndarray | None) -> np.ndarray | None:
    """Return ``array`` marked read-only (the same object), or ``None``."""
    if array is not None:
        array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class Landmark:
    """One of the 21 points of a hand.

    Attributes:
        id: 0..20, equal to ``int(name)``.
        normalized: ``(x, y)`` as fractions of image width/height (see ``core.coordinates``).
        pixel: ``(x, y)`` in pixels of the processed frame (floats).
        z: relative depth (wrist = 0, negative = closer). Not metric.
        in_frame: whether ``normalized`` lies inside the image.
        visibility, presence: per-point scores if the detector provides them.
            MediaPipe 1.4.0 does not (verified 2026-12-17), so these are ``None``.
    """

    id: int
    name: LandmarkName
    normalized: Point
    pixel: Point
    z: float
    in_frame: bool
    visibility: float | None = None
    presence: float | None = None


@dataclass(frozen=True, slots=True)
class Fingertip:
    """One fingertip with its identity, coordinates and status.

    When ``status`` is ``LOST`` the coordinates are ``None`` and must not be used.
    ``confidence`` is the hand-level handedness score (MediaPipe gives no
    per-point confidence).
    """

    id: FingertipId
    normalized: Point | None
    pixel: Point | None
    z: float | None
    in_frame: bool | None
    status: PointStatus
    confidence: float | None

    @property
    def side(self) -> HandSide:
        return self.id.side

    @property
    def finger(self) -> Finger:
        return self.id.finger

    @property
    def landmark_id(self) -> int:
        return self.id.landmark_id

    @property
    def valid(self) -> bool:
        """True when the coordinates may be used (``FRESH`` or ``HELD``)."""
        return self.status is not PointStatus.LOST

    @classmethod
    def lost(cls, fingertip_id: FingertipId) -> "Fingertip":
        return cls(fingertip_id, None, None, None, None, PointStatus.LOST, None)


@dataclass(frozen=True, slots=True)
class Hand:
    """One tracked hand with all 21 landmarks and its 5 fingertips.

    Attributes:
        side: the person's own hand (after any mirroring correction).
        handedness_score: model confidence in ``side``, 0..1.
        landmarks: 21 ``Landmark`` objects; ``landmarks[i].id == i``.
        fingertips: 5 ``Fingertip`` objects, thumb to pinky.
        frame_size: ``(width, height)`` of the frame the coordinates refer to.
        bounding_box: ``(x, y, w, h)`` integer pixels around all landmarks,
            clipped to the frame.
        world_landmarks: read-only ``(21, 3)`` array in metres (origin at the
            hand's centre) or ``None``.
        raw_label: the detector's label before mirroring correction.
        status / frames_since_seen: ``FRESH`` and 0 for a hand detected in
            this frame; the tracker (Phase 8) uses ``HELD`` for a recently lost hand.
    """

    side: HandSide
    handedness_score: float
    landmarks: tuple[Landmark, ...]
    fingertips: tuple[Fingertip, ...]
    frame_size: FrameSize
    bounding_box: tuple[int, int, int, int]
    world_landmarks: np.ndarray | None = None
    raw_label: str = ""
    status: PointStatus = PointStatus.FRESH
    frames_since_seen: int = 0

    def landmark(self, name: LandmarkName | int) -> Landmark:
        return self.landmarks[int(name)]

    def fingertip(self, finger: Finger) -> Fingertip:
        return self.fingertips[_FINGER_ORDER[finger]]

    @property
    def wrist(self) -> Landmark:
        return self.landmarks[LandmarkName.WRIST]

    @property
    def thumb_tip(self) -> Fingertip:
        return self.fingertips[0]

    @property
    def index_tip(self) -> Fingertip:
        return self.fingertips[1]

    @property
    def middle_tip(self) -> Fingertip:
        return self.fingertips[2]

    @property
    def ring_tip(self) -> Fingertip:
        return self.fingertips[3]

    @property
    def pinky_tip(self) -> Fingertip:
        return self.fingertips[4]

    @property
    def all_landmarks_in_frame(self) -> bool:
        return all(lm.in_frame for lm in self.landmarks)


_FINGER_ORDER = {finger: i for i, finger in enumerate(Finger)}


class TrackingState(Enum):
    """Headline state of a frame; see ``tracking.tracking_state`` for the rules."""

    INITIALIZING = "initializing"
    NO_HANDS = "no_hands"
    ONE_HAND_DETECTED = "one_hand_detected"
    BOTH_HANDS_DETECTED = "both_hands_detected"
    FINGERTIPS_AVAILABLE = "fingertips_available"
    QUADRILATERAL_VALID = "quadrilateral_valid"
    QUADRILATERAL_INVALID = "quadrilateral_invalid"
    TRACKING_LOST = "tracking_lost"


@dataclass(frozen=True, slots=True)
class TrackingStatus:
    """Detailed facts about a frame plus one headline ``state``.

    Attributes:
        state: the single most relevant ``TrackingState``.
        hands_detected: hands measured in this frame (``FRESH`` only), 0-2.
        left_available, right_available: hand usable (``FRESH`` or ``HELD``).
        left_status, right_status: ``FRESH``, ``HELD`` or ``LOST``.
        all_landmarks_available: at least one hand is available and every
            landmark of every available hand lies inside the frame.
        fingertips_available: the valid fingertips.
        selected_fingertips_available: all fingertips chosen for the
            quadrilateral are valid.
        quadrilateral_valid: a valid quadrilateral exists (False when disabled).
        message: a short human-readable explanation.
    """

    state: TrackingState
    hands_detected: int
    left_available: bool
    right_available: bool
    left_status: PointStatus
    right_status: PointStatus
    all_landmarks_available: bool
    fingertips_available: frozenset
    selected_fingertips_available: bool
    quadrilateral_valid: bool
    message: str


class QuadIssue(Enum):
    """Why a quadrilateral is invalid (several can apply at once)."""

    MISSING_POINTS = "missing points"          # a selected fingertip is not available
    DUPLICATE_POINTS = "duplicate points"      # two corners (almost) coincide
    COLLINEAR = "collinear points"             # three corners (almost) on one line
    SELF_INTERSECTING = "self-intersecting"    # edges cross (safety check after ordering)
    NON_CONVEX = "non-convex"                  # one corner inside the triangle of the others
    TOO_SMALL = "too small"                    # area below the configured minimum
    OUT_OF_BOUNDS = "out of bounds"            # a corner lies outside the frame


@dataclass(frozen=True, slots=True)
class Quadrilateral:
    """Four ordered corners and the result of validating them.

    Attributes:
        vertices: read-only ``(4, 2)`` float64 pixel array, ordered clockwise on
            screen (image y points down) starting from the corner nearest the
            top-left; ``None`` if points were missing.
        source_order: for each vertex, the index of the input point it came from.
        valid: True if no disqualifying issue was found.
        issues: every issue found (including ones the config allows).
        area: area in square pixels (0 when vertices is None).
        is_convex: True for a convex quadrilateral.
        input_crossed: connecting the inputs in the given order would make
            crossing edges (e.g. crossed hands); ordering fixed this.
        bounding_rect: ``(x, y, w, h)`` integer pixels around the vertices,
            clipped to the frame when the frame size is known; ``None`` if no vertices.
    """

    vertices: np.ndarray | None
    source_order: tuple[int, ...]
    valid: bool
    issues: tuple[QuadIssue, ...]
    area: float
    is_convex: bool
    input_crossed: bool
    bounding_rect: tuple[int, int, int, int] | None

    @property
    def message(self) -> str:
        if self.valid:
            return "valid"
        return ", ".join(issue.value for issue in self.issues)


@dataclass(frozen=True, slots=True)
class Selection:
    """Image outputs for a valid quadrilateral. Disabled outputs are ``None``.

    All arrays are new buffers (never views of the input frame) and read-only.

    Attributes:
        bounding_rect: ``(x, y, w, h)`` pixels, clipped to the frame.
        mask: ``(H, W)`` ``uint8`` full-frame mask; ``mask[y, x]`` matches ``frame[y, x]``.
        region_bgra: ``(h, w, 4)`` cut-out of ``bounding_rect``; pixel
            ``region_bgra[r, c]`` is ``frame[y + r, x + c]``; alpha 0 outside.
        warped: perspective-corrected image (``(h, w, 3)``, same colour order as the frame).
        warp_matrix: ``3 x 3`` matrix mapping frame pixel coordinates to
            ``warped`` pixel coordinates (invert it to map back).
    """

    bounding_rect: tuple[int, int, int, int]
    mask: np.ndarray | None = None
    region_bgra: np.ndarray | None = None
    warped: np.ndarray | None = None
    warp_matrix: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class Timings:
    """Per-stage durations of one ``process_frame`` call, in milliseconds.

    A stage that did not run (disabled, or skipped because the quadrilateral
    was invalid) is ``None``. ``capture_ms`` is filled only by
    ``HandTrackingEngine.stream``. ``fps`` is the engine's processing rate over
    recent frames (wall clock; ``None`` for the first frame).
    """

    detection_ms: float
    landmark_ms: float
    smoothing_ms: float
    fingertip_ms: float
    quadrilateral_ms: float | None
    mask_ms: float | None
    extraction_ms: float | None
    perspective_ms: float | None
    total_ms: float
    capture_ms: float | None = None
    fps: float | None = None


@dataclass(frozen=True, slots=True)
class FrameResult:
    """Everything the engine found in one frame.

    All coordinates refer to the exact array passed to ``process_frame``.

    Attributes:
        frame_index: 0 for the first frame after ``start()``/``reset()``.
        timestamp_ms: the (strictly increasing) timestamp used for this frame.
        frame_size: ``(width, height)``.
        left_hand / right_hand: the user's real left / right hand (smoothed), or ``None``.
        fingertips: all 10 ``FingertipId`` keys, always present; check ``.valid``.
        status: headline state plus detailed flags.
        quadrilateral: ``None`` when disabled in the config.
        selection: ``None`` when no output is enabled or the quadrilateral is invalid.
        timings: per-stage durations.
        raw_left_hand / raw_right_hand: unsmoothed hands, only with ``keep_raw=True``.
    """

    frame_index: int
    timestamp_ms: int
    frame_size: FrameSize
    left_hand: "Hand | None"
    right_hand: "Hand | None"
    fingertips: "Mapping[FingertipId, Fingertip]"
    status: "TrackingStatus"
    quadrilateral: "Quadrilateral | None"
    selection: "Selection | None"
    timings: Timings
    raw_left_hand: "Hand | None" = None
    raw_right_hand: "Hand | None" = None

    @property
    def hands(self) -> "tuple[Hand, ...]":
        return tuple(h for h in (self.left_hand, self.right_hand) if h is not None)

    @property
    def quadrilateral_valid(self) -> bool:
        return self.quadrilateral is not None and self.quadrilateral.valid

    def fingertip(self, fingertip_id: "FingertipId") -> "Fingertip":
        return self.fingertips[fingertip_id]

    def hand(self, side: "HandSide") -> "Hand | None":
        return self.left_hand if side is HandSide.LEFT else self.right_hand
