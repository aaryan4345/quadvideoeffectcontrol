"""Fingertip identification.

Fingertips are landmarks 4 (thumb), 8 (index), 12 (middle), 16 (ring) and
20 (pinky) of each hand. This module turns them into ``Fingertip`` objects with
an explicit identity (``FingertipId``), and builds the full set of 10 for a
frame, marking missing ones ``LOST`` with no coordinates.

Pure Python: no MediaPipe, no OpenCV.
"""

from __future__ import annotations

from collections.abc import Sequence

from hand_tracking.core.models import (
    Finger,
    Fingertip,
    FingertipId,
    Hand,
    HandSide,
    Landmark,
    PointStatus,
)


def fingertips_from_landmarks(
    side: HandSide,
    landmarks: Sequence[Landmark],
    status: PointStatus = PointStatus.FRESH,
    confidence: float | None = None,
) -> tuple[Fingertip, ...]:
    """Build the 5 fingertips (thumb to pinky) of one hand from its 21 landmarks."""
    if len(landmarks) != 21:
        raise ValueError(f"expected 21 landmarks, got {len(landmarks)}")
    tips = []
    for finger in Finger:
        landmark = landmarks[int(finger.tip_landmark_id)]
        tips.append(
            Fingertip(
                id=FingertipId.of(side, finger),
                normalized=landmark.normalized,
                pixel=landmark.pixel,
                z=landmark.z,
                in_frame=landmark.in_frame,
                status=status,
                confidence=confidence,
            )
        )
    return tuple(tips)


def extract_fingertips(left: Hand | None, right: Hand | None) -> dict[FingertipId, Fingertip]:
    """All 10 fingertips for a frame, in ``FingertipId`` order.

    Every key is always present. Fingertips of a missing hand are ``LOST``
    with ``None`` coordinates.
    """
    hands = {HandSide.LEFT: left, HandSide.RIGHT: right}
    for side, hand in hands.items():
        if hand is not None and hand.side is not side:
            raise ValueError(f"{side.value} slot received a {hand.side.value} hand")
    result: dict[FingertipId, Fingertip] = {}
    for fingertip_id in FingertipId:
        hand = hands[fingertip_id.side]
        result[fingertip_id] = (
            hand.fingertip(fingertip_id.finger) if hand is not None else Fingertip.lost(fingertip_id)
        )
    return result


def select_points(
    fingertips: dict[FingertipId, Fingertip], selection: Sequence[FingertipId]
) -> list[tuple[float, float] | None]:
    """Pixel points of the selected fingertips, ``None`` where a fingertip is not valid.

    This is the bridge from tracking to the hand-independent geometry module.
    """
    points: list[tuple[float, float] | None] = []
    for fingertip_id in selection:
        tip = fingertips[fingertip_id]
        points.append(tip.pixel if tip.valid else None)
    return points
