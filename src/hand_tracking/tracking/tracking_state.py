"""Tracking state evaluation.

Several facts can hold at once (both hands visible AND a valid quadrilateral),
so ``TrackingStatus`` carries every individual fact plus one headline
``state``: the first rule below that applies.

  1. INITIALIZING           no frame processed yet
  2. TRACKING_LOST          a hand is HELD, or became LOST within lost_display_ms
  3. QUADRILATERAL_VALID    quad enabled, its 4 fingertips valid, quad valid
  4. QUADRILATERAL_INVALID  quad enabled, its 4 fingertips valid, quad invalid
  5. FINGERTIPS_AVAILABLE   the selected fingertips are all valid (quad disabled)
  6. BOTH_HANDS_DETECTED    two hands available
  7. ONE_HAND_DETECTED      one hand available
  8. NO_HANDS               otherwise

Applications that need detail should read the individual fields rather than
the headline state.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from hand_tracking.core.models import (
    Fingertip,
    FingertipId,
    Hand,
    HandSide,
    PointStatus,
    TrackingState,
    TrackingStatus,
)


def _status(hand: Hand | None) -> PointStatus:
    return PointStatus.LOST if hand is None else hand.status


def evaluate_status(
    *,
    initialized: bool,
    left: Hand | None,
    right: Hand | None,
    fingertips: Mapping[FingertipId, Fingertip],
    selected: Sequence[FingertipId] = (),
    recently_lost: Collection[HandSide] = (),
    quadrilateral_enabled: bool = False,
    quadrilateral_valid: bool | None = None,
    quadrilateral_issue: str = "",
) -> TrackingStatus:
    """Compute the ``TrackingStatus`` for one frame from plain facts."""
    hands = [h for h in (left, right) if h is not None]
    fresh = sum(1 for h in hands if h.status is PointStatus.FRESH)
    held = [h for h in hands if h.status is PointStatus.HELD]
    valid_tips = frozenset(fid for fid, tip in fingertips.items() if tip.valid)
    selected_ok = bool(selected) and all(fid in valid_tips for fid in selected)
    all_landmarks = bool(hands) and all(h.all_landmarks_in_frame for h in hands)
    quad_ok = bool(quadrilateral_enabled and selected_ok and quadrilateral_valid)

    if not initialized:
        state, message = TrackingState.INITIALIZING, "Waiting for the first frame"
    elif held or recently_lost:
        sides = sorted({h.side.value for h in held} | {s.value for s in recently_lost})
        state, message = TrackingState.TRACKING_LOST, f"Tracking lost: {', '.join(sides)} hand"
    elif quadrilateral_enabled and selected_ok:
        if quadrilateral_valid:
            state, message = TrackingState.QUADRILATERAL_VALID, "Quadrilateral valid"
        else:
            reason = f": {quadrilateral_issue}" if quadrilateral_issue else ""
            state, message = TrackingState.QUADRILATERAL_INVALID, f"Quadrilateral invalid{reason}"
    elif selected_ok:
        state, message = TrackingState.FINGERTIPS_AVAILABLE, "Selected fingertips available"
    elif len(hands) == 2:
        missing = [fid.name.lower() for fid in selected if fid not in valid_tips]
        state = TrackingState.BOTH_HANDS_DETECTED
        message = "Both hands detected" + (f"; missing {', '.join(missing)}" if missing else "")
    elif len(hands) == 1:
        state, message = TrackingState.ONE_HAND_DETECTED, f"Only the {hands[0].side.value} hand detected"
    else:
        state, message = TrackingState.NO_HANDS, "No hands detected"

    return TrackingStatus(
        state=state,
        hands_detected=fresh,
        left_available=left is not None,
        right_available=right is not None,
        left_status=_status(left),
        right_status=_status(right),
        all_landmarks_available=all_landmarks,
        fingertips_available=valid_tips,
        selected_fingertips_available=selected_ok,
        quadrilateral_valid=quad_ok,
        message=message,
    )
