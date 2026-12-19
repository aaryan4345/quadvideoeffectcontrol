"""Turn raw detections into ``Hand`` objects with named landmarks.

Responsibilities:
  * name the 21 landmarks and compute pixel coordinates for the frame size;
  * flag points outside the image (kept, never clamped);
  * convert the detector's label to ``HandSide``, swapping it when the input
    frames are mirrored (MediaPipe labels refer to the person's own hands only
    for un-mirrored images);
  * build the 5 fingertips of each hand;
  * assign at most one hand per side for the frame.

Pure NumPy: no MediaPipe import, so it is testable with synthetic detections.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hand_tracking.core.coordinates import FrameSize
from hand_tracking.core.models import NUM_LANDMARKS, Hand, HandSide, Landmark, LandmarkName, PointStatus, readonly
from hand_tracking.detection.fingertip_extractor import fingertips_from_landmarks

_LABELS = {"left": HandSide.LEFT, "right": HandSide.RIGHT}


@dataclass(frozen=True)
class HandAssignment:
    """At most one hand per side, plus any hand that could not be placed.

    ``unassigned`` is non-empty only when the detector gave two hands the same
    label in one frame. This module keeps the higher-scoring one; resolving the
    other by motion continuity is the tracker's job (Phase 8).
    """

    left: Hand | None
    right: Hand | None
    unassigned: tuple[Hand, ...] = ()


def label_to_side(label: str, input_is_mirrored: bool = False) -> HandSide | None:
    """Map a detector label (``"Left"``/``"Right"``) to the person's own hand."""
    side = _LABELS.get(label.strip().lower())
    if side is None:
        return None
    return side.other if input_is_mirrored else side


def _bounding_box(pixels: np.ndarray, frame_size: FrameSize) -> tuple[int, int, int, int]:
    width, height = frame_size
    x0 = min(max(math.floor(float(pixels[:, 0].min())), 0), width)
    y0 = min(max(math.floor(float(pixels[:, 1].min())), 0), height)
    x1 = min(max(math.ceil(float(pixels[:, 0].max())), 0), width)
    y1 = min(max(math.ceil(float(pixels[:, 1].max())), 0), height)
    return (x0, y0, x1 - x0, y1 - y0)


def build_hand(
    side: HandSide,
    score: float,
    landmarks_norm: np.ndarray,
    frame_size: FrameSize,
    *,
    world_landmarks: np.ndarray | None = None,
    visibility: np.ndarray | None = None,
    presence: np.ndarray | None = None,
    raw_label: str = "",
    status: PointStatus = PointStatus.FRESH,
    frames_since_seen: int = 0,
) -> Hand:
    """Build a ``Hand`` from a ``(21, 3)`` array of normalized ``x, y, z``.

    Used by ``LandmarkProcessor`` and by the tracker after smoothing, so both
    produce identical structures.
    """
    landmarks_norm = np.asarray(landmarks_norm, dtype=np.float64)
    if landmarks_norm.shape != (NUM_LANDMARKS, 3):
        raise ValueError(f"landmarks must have shape (21, 3), got {landmarks_norm.shape}")
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError(f"frame size must be positive, got {frame_size}")

    pixels = landmarks_norm[:, :2] * np.array([width, height], dtype=np.float64)
    inside = (
        (landmarks_norm[:, 0] >= 0.0) & (landmarks_norm[:, 0] <= 1.0)
        & (landmarks_norm[:, 1] >= 0.0) & (landmarks_norm[:, 1] <= 1.0)
    )
    landmarks = tuple(
        Landmark(
            id=i,
            name=LandmarkName(i),
            normalized=(float(landmarks_norm[i, 0]), float(landmarks_norm[i, 1])),
            pixel=(float(pixels[i, 0]), float(pixels[i, 1])),
            z=float(landmarks_norm[i, 2]),
            in_frame=bool(inside[i]),
            visibility=None if visibility is None else float(visibility[i]),
            presence=None if presence is None else float(presence[i]),
        )
        for i in range(NUM_LANDMARKS)
    )
    world = None
    if world_landmarks is not None:
        world = readonly(np.array(world_landmarks, dtype=np.float32, copy=True))
    return Hand(
        side=side,
        handedness_score=float(score),
        landmarks=landmarks,
        fingertips=fingertips_from_landmarks(side, landmarks, status, float(score)),
        frame_size=(int(width), int(height)),
        bounding_box=_bounding_box(pixels, frame_size),
        world_landmarks=world,
        raw_label=raw_label,
        status=status,
        frames_since_seen=frames_since_seen,
    )


class LandmarkProcessor:
    """Convert ``RawDetection`` objects into ``Hand`` objects.

    Args:
        input_is_mirrored: set ``True`` if the frames given to the detector were
            horizontally flipped (selfie view). Labels are then swapped so that
            ``HandSide.LEFT`` is still the user's real left hand. Coordinates
            are not changed; they always describe the frame as supplied.
    """

    def __init__(self, input_is_mirrored: bool = False) -> None:
        self.input_is_mirrored = input_is_mirrored

    def process(self, detections: Sequence, frame_size: FrameSize) -> list[Hand]:
        """Build one ``Hand`` per detection with a known label (others are skipped)."""
        hands: list[Hand] = []
        for detection in detections:
            side = label_to_side(detection.label, self.input_is_mirrored)
            if side is None:
                continue
            hands.append(
                build_hand(
                    side,
                    detection.score,
                    detection.landmarks,
                    frame_size,
                    world_landmarks=detection.world_landmarks,
                    visibility=detection.visibility,
                    presence=detection.presence,
                    raw_label=detection.label,
                )
            )
        return hands

    @staticmethod
    def assign(hands: Sequence[Hand]) -> HandAssignment:
        """Pick at most one hand per side, preferring the higher handedness score."""
        best: dict[HandSide, Hand] = {}
        unassigned: list[Hand] = []
        for hand in sorted(hands, key=lambda h: h.handedness_score, reverse=True):
            if hand.side in best:
                unassigned.append(hand)
            else:
                best[hand.side] = hand
        return HandAssignment(best.get(HandSide.LEFT), best.get(HandSide.RIGHT), tuple(unassigned))
