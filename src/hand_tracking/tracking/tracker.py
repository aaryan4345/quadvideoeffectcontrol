"""Hand tracker: stable LEFT/RIGHT identities, smoothing and loss handling.

Input each frame: the ``Hand`` objects built by ``LandmarkProcessor`` (zero to
two, labels possibly wrong for a moment) and the frame timestamp.
Output: at most one ``Hand`` per side, smoothed, with ``FRESH`` / ``HELD`` status.

Identity rules (MediaPipe labels were verified correct in live tests, so they
are trusted by default; the rules below only repair short glitches):
  * Two hands with different labels: assigned by label.
  * Two hands with the same label: assigned to minimise wrist movement from
    each side's last position; with no history, the higher score keeps its
    label and the other hand takes the other side.
  * One hand: assigned by label, unless that side has no live track while the
    other side's track was last seen within ``max_switch_distance`` of this
    hand. Then it is treated as the same hand with a flipped label and kept
    on its old side until the new label persists for
    ``handedness_switch_frames`` frames.

Loss rules:
  * A side with no hand this frame is ``HELD`` (last smoothed position) for at
    most ``hold_frames`` frames and ``hold_ms`` milliseconds, then ``LOST``:
    it returns ``None`` and its filter is reset. Old coordinates are never
    reused beyond the hold window.
  * A wrist jump larger than ``jump_reset_distance`` restarts the filter, so
    the output does not slide across the frame.

Not thread-safe; one tracker per stream.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from hand_tracking.core.configuration import SmoothingConfig
from hand_tracking.core.coordinates import FrameSize
from hand_tracking.core.models import Hand, HandSide, PointStatus
from hand_tracking.detection.landmark_processor import build_hand
from hand_tracking.tracking.smoothing import Filter, make_filter


def _norm_array(hand: Hand) -> np.ndarray:
    return np.array([(*lm.normalized, lm.z) for lm in hand.landmarks], dtype=np.float64)


def _wrist(hand: Hand) -> np.ndarray:
    return np.array(hand.wrist.normalized, dtype=np.float64)


@dataclass
class _Track:
    side: HandSide
    filter: Filter
    active: bool = False
    smoothed: np.ndarray | None = None  # (21, 3) normalized
    wrist: np.ndarray | None = None     # last measured wrist (raw), normalized
    score: float = 0.0
    raw_label: str = ""
    world: np.ndarray | None = None
    last_seen_ms: int = 0
    frames_since_seen: int = 0
    lost_at_ms: int | None = None       # when the track last became LOST

    def reset(self) -> None:
        self.filter.reset()
        self.active = False
        self.smoothed = None
        self.wrist = None
        self.frames_since_seen = 0


@dataclass(frozen=True)
class TrackerOutput:
    """Hands after tracking. ``raw_*`` are the unsmoothed hands of this frame."""

    left: Hand | None
    right: Hand | None
    raw_left: Hand | None = None
    raw_right: Hand | None = None
    recently_lost: frozenset = field(default_factory=frozenset)  # sides lost within lost_display_ms

    def hand(self, side: HandSide) -> Hand | None:
        return self.left if side is HandSide.LEFT else self.right


class HandTracker:
    def __init__(self, config: SmoothingConfig | None = None) -> None:
        self._config = config or SmoothingConfig()
        self._tracks = {side: _Track(side, make_filter(self._config)) for side in HandSide}
        self._pending_flip: dict[HandSide, int] = {side: 0 for side in HandSide}
        self.frames_processed = 0

    @property
    def config(self) -> SmoothingConfig:
        return self._config

    def update_config(self, config: SmoothingConfig) -> None:
        """Change settings live. Filters restart if the smoothing settings changed."""
        old, self._config = self._config, config
        if (old.method, old.min_cutoff, old.beta, old.d_cutoff, old.alpha) != (
            config.method, config.min_cutoff, config.beta, config.d_cutoff, config.alpha
        ):
            for track in self._tracks.values():
                track.filter = make_filter(config)

    def reset(self) -> None:
        """Forget all tracks (e.g. after switching camera)."""
        for track in self._tracks.values():
            track.reset()
            track.lost_at_ms = None
        self._pending_flip = {side: 0 for side in HandSide}
        self.frames_processed = 0

    # ---------------------------------------------------------------- update
    def update(self, hands: Sequence[Hand], timestamp_ms: int, frame_size: FrameSize) -> TrackerOutput:
        self.frames_processed += 1
        assigned = self._assign(list(hands)[:2])
        output: dict[HandSide, Hand | None] = {}
        for side in HandSide:
            track = self._tracks[side]
            hand = assigned.get(side)
            if hand is not None:
                output[side] = self._update_seen(track, hand, timestamp_ms, frame_size)
            else:
                output[side] = self._update_missing(track, timestamp_ms, frame_size)
        recently_lost = frozenset(
            side for side, track in self._tracks.items()
            if not track.active and track.lost_at_ms is not None
            and timestamp_ms - track.lost_at_ms <= self._config.lost_display_ms
        )
        return TrackerOutput(
            left=output[HandSide.LEFT],
            right=output[HandSide.RIGHT],
            raw_left=assigned.get(HandSide.LEFT),
            raw_right=assigned.get(HandSide.RIGHT),
            recently_lost=recently_lost,
        )

    # -------------------------------------------------------------- identity
    def _distance(self, side: HandSide, hand: Hand) -> float:
        track = self._tracks[side]
        if not track.active or track.wrist is None:
            return float("inf")
        return float(np.linalg.norm(_wrist(hand) - track.wrist))

    def _assign(self, hands: list[Hand]) -> dict[HandSide, Hand]:
        if not hands:
            self._pending_flip = {side: 0 for side in HandSide}
            return {}
        if len(hands) == 2:
            a, b = hands
            self._pending_flip = {side: 0 for side in HandSide}
            if a.side is not b.side:
                return {a.side: a, b.side: b}
            # Same label twice: choose the pairing with the least wrist movement.
            L, R = HandSide.LEFT, HandSide.RIGHT
            cost_ab = self._distance(L, a) + self._distance(R, b)
            cost_ba = self._distance(L, b) + self._distance(R, a)
            if np.isfinite(cost_ab) or np.isfinite(cost_ba):
                first, second = (a, b) if cost_ab <= cost_ba else (b, a)
                return {L: self._as_side(first, L), R: self._as_side(second, R)}
            stronger, weaker = sorted(hands, key=lambda h: h.handedness_score, reverse=True)
            return {stronger.side: stronger, stronger.side.other: self._as_side(weaker, stronger.side.other)}

        (hand,) = hands
        label_side, other_side = hand.side, hand.side.other
        label_track, other_track = self._tracks[label_side], self._tracks[other_side]
        looks_like_other = (
            not label_track.active
            and other_track.active
            and self._distance(other_side, hand) <= self._config.max_switch_distance
        )
        if looks_like_other:
            self._pending_flip[label_side] += 1
            if self._pending_flip[label_side] < self._config.handedness_switch_frames:
                return {other_side: self._as_side(hand, other_side)}
            # The new label persisted: accept it; the old side's track ends.
            other_track.reset()
            other_track.lost_at_ms = None
        self._pending_flip = {side: 0 for side in HandSide}
        return {label_side: hand}

    @staticmethod
    def _as_side(hand: Hand, side: HandSide) -> Hand:
        if hand.side is side:
            return hand
        return build_hand(side, hand.handedness_score, _norm_array(hand), hand.frame_size,
                          world_landmarks=hand.world_landmarks, raw_label=hand.raw_label)

    # ------------------------------------------------------------ per track
    def _update_seen(self, track: _Track, hand: Hand, timestamp_ms: int, frame_size: FrameSize) -> Hand:
        raw = _norm_array(hand)
        wrist = raw[0, :2]
        if track.active and track.wrist is not None:
            if np.linalg.norm(wrist - track.wrist) > self._config.jump_reset_distance:
                track.filter.reset()
        else:
            track.filter.reset()
        track.smoothed = track.filter(raw, timestamp_ms / 1000.0)
        track.wrist = wrist
        track.active = True
        track.score = hand.handedness_score
        track.raw_label = hand.raw_label
        track.world = hand.world_landmarks
        track.last_seen_ms = timestamp_ms
        track.frames_since_seen = 0
        track.lost_at_ms = None
        return build_hand(track.side, track.score, track.smoothed, frame_size,
                          world_landmarks=track.world, raw_label=track.raw_label)

    def _update_missing(self, track: _Track, timestamp_ms: int, frame_size: FrameSize) -> Hand | None:
        if not track.active:
            return None
        track.frames_since_seen += 1
        within_frames = track.frames_since_seen <= self._config.hold_frames
        within_time = timestamp_ms - track.last_seen_ms <= self._config.hold_ms
        if within_frames and within_time and track.smoothed is not None:
            return build_hand(track.side, track.score, track.smoothed, frame_size,
                              world_landmarks=track.world, raw_label=track.raw_label,
                              status=PointStatus.HELD, frames_since_seen=track.frames_since_seen)
        track.reset()
        track.lost_at_ms = timestamp_ms
        return None
