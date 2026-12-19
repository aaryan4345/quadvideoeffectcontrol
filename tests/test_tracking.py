"""Smoothing, tracker and tracking-state tests (synthetic timelines, no webcam)."""

from __future__ import annotations

import numpy as np
import pytest

from hand_tracking import (
    ConfigurationError,
    FingertipId,
    HandSide,
    HandTracker,
    LandmarkProcessor,
    PointStatus,
    SmoothingConfig,
    TrackingState,
    evaluate_status,
    extract_fingertips,
)
from hand_tracking.tracking import EmaFilter, OneEuroFilter, PassThroughFilter
from tests.fakes import detection, user_left, user_right

FRAME = (1280, 720)
DT = 33  # ms per frame
PROCESSOR = LandmarkProcessor()
QUAD = (FingertipId.LEFT_THUMB, FingertipId.LEFT_INDEX, FingertipId.RIGHT_THUMB, FingertipId.RIGHT_INDEX)


def hands(*detections):
    return PROCESSOR.process(list(detections), FRAME)


def run(tracker, timeline, start_ms=0):
    """Feed a list of detection lists; return the list of TrackerOutputs."""
    return [tracker.update(hands(*dets), start_ms + i * DT, FRAME) for i, dets in enumerate(timeline)]


def no_smoothing(**kwargs):
    return SmoothingConfig(method="none", **kwargs)


# ================================================================ filters
def test_one_euro_constant_input_is_unchanged():
    f = OneEuroFilter()
    for i in range(20):
        out = f(np.array([0.3, 0.4]), i / 30)
    np.testing.assert_allclose(out, [0.3, 0.4])


def test_one_euro_reduces_jitter_when_still():
    rng = np.random.default_rng(1)
    noisy = 0.5 + rng.normal(0, 0.002, size=300)
    f = OneEuroFilter(min_cutoff=1.0, beta=5.0)
    out = np.array([f(np.array([v]), i / 30)[0] for i, v in enumerate(noisy)])
    assert out[30:].std() < noisy[30:].std() / 3


def test_one_euro_beta_reduces_lag_when_moving():
    # Hand moving at 1 frame-width per second.
    times = np.arange(60) / 30
    positions = 0.1 + 1.0 * times
    lags = {}
    for beta in (0.0, 5.0):
        f = OneEuroFilter(min_cutoff=1.0, beta=beta)
        outs = [f(np.array([p]), t)[0] for p, t in zip(positions, times)]
        lags[beta] = abs(positions[-1] - outs[-1])
    assert lags[5.0] < lags[0.0] / 2


def test_one_euro_ignores_non_increasing_time():
    f = OneEuroFilter()
    f(np.array([0.0]), 1.0)
    first = f(np.array([1.0]), 1.1)
    assert f(np.array([5.0]), 1.1)[0] == pytest.approx(first[0])


def test_one_euro_reset():
    f = OneEuroFilter()
    f(np.array([0.0]), 0.0)
    f.reset()
    assert f(np.array([0.9]), 0.1)[0] == pytest.approx(0.9)


def test_ema_and_pass_through():
    ema = EmaFilter(alpha=0.25)
    ema(np.array([0.0]), 0)
    assert ema(np.array([1.0]), 0.03)[0] == pytest.approx(0.25)
    assert EmaFilter(alpha=1.0)(np.array([0.7]), 0)[0] == pytest.approx(0.7)
    value = np.array([0.1, 0.2])
    out = PassThroughFilter()(value, 0)
    np.testing.assert_array_equal(out, value)
    assert out is not value


@pytest.mark.parametrize("kwargs", [
    {"method": "kalman"}, {"min_cutoff": 0}, {"beta": -1}, {"alpha": 0}, {"alpha": 1.5},
    {"hold_frames": -1}, {"hold_ms": -5}, {"max_switch_distance": 0}, {"jump_reset_distance": 0},
])
def test_invalid_smoothing_config(kwargs):
    with pytest.raises(ConfigurationError):
        SmoothingConfig(**kwargs)


# ========================================================== hand presence
def test_both_hands_detected():
    out = run(HandTracker(), [[user_left(), user_right()]])[0]
    assert out.left.side is HandSide.LEFT and out.right.side is HandSide.RIGHT
    assert out.left.status is PointStatus.FRESH and out.right.status is PointStatus.FRESH


def test_only_left_only_right_and_none():
    left_only, right_only, none = run(HandTracker(), [[user_left()], [user_right(center=(0.2, 0.7))], []],)
    assert left_only.left is not None and left_only.right is None
    assert right_only.right is not None
    assert none.right is not None and none.right.status is PointStatus.HELD  # just disappeared


def test_first_frame_output_equals_measurement():
    det = user_left()
    out = run(HandTracker(), [[det]])[0]
    np.testing.assert_allclose([lm.normalized for lm in out.left.landmarks], det.landmarks[:, :2], atol=1e-6)


def test_raw_hands_are_reported():
    out = run(HandTracker(), [[user_left()]])[0]
    assert out.raw_left is not None and out.raw_right is None


# =========================================================== loss and hold
def test_temporary_loss_is_held_then_lost():
    config = no_smoothing(hold_frames=3, hold_ms=1000)
    timeline = [[user_left()]] + [[]] * 4
    outs = run(HandTracker(config), timeline)
    for n in (1, 2, 3):
        hand = outs[n].left
        assert hand.status is PointStatus.HELD and hand.frames_since_seen == n
        assert hand.index_tip.status is PointStatus.HELD and hand.index_tip.valid
        assert hand.index_tip.pixel == outs[0].left.index_tip.pixel
    assert outs[4].left is None  # beyond hold_frames: no stale coordinates


def test_hold_time_limit():
    config = no_smoothing(hold_frames=10, hold_ms=100)
    tracker = HandTracker(config)
    tracker.update(hands(user_left()), 0, FRAME)
    assert tracker.update([], 90, FRAME).left.status is PointStatus.HELD
    assert tracker.update([], 150, FRAME).left is None  # 150 ms > hold_ms


def test_hold_disabled():
    outs = run(HandTracker(no_smoothing(hold_frames=0)), [[user_left()], []])
    assert outs[1].left is None


def test_recovery_after_loss_starts_fresh():
    timeline = [[user_left(center=(0.7, 0.7))]] + [[]] * 6 + [[user_left(center=(0.4, 0.5))]]
    outs = run(HandTracker(SmoothingConfig()), timeline)
    back = outs[-1].left
    assert back.status is PointStatus.FRESH and back.frames_since_seen == 0
    # Filter was reset: no smoothing toward the old position.
    assert back.wrist.normalized == pytest.approx((0.4, 0.5))


def test_recently_lost_reported_then_cleared():
    config = no_smoothing(hold_frames=1, hold_ms=1000, lost_display_ms=100)
    tracker = HandTracker(config)
    tracker.update(hands(user_left()), 0, FRAME)
    assert tracker.update([], 33, FRAME).left.status is PointStatus.HELD
    lost = tracker.update([], 66, FRAME)
    assert lost.left is None and HandSide.LEFT in lost.recently_lost
    assert HandSide.LEFT not in tracker.update([], 200, FRAME).recently_lost


# ================================================================ identity
def test_short_label_flip_is_ignored_then_accepted():
    config = no_smoothing(handedness_switch_frames=3, hold_frames=0)
    pos = dict(center=(0.6, 0.6))
    timeline = [[detection("Left", **pos)]] + [[detection("Right", mirror=True, **pos)]] * 3
    outs = run(HandTracker(config), timeline)
    assert outs[1].left is not None and outs[1].right is None  # flip 1: still LEFT
    assert outs[2].left is not None and outs[2].right is None  # flip 2: still LEFT
    assert outs[3].right is not None and outs[3].left is None  # flip 3: accepted
    assert outs[1].left.raw_label == "Right"


def test_label_change_far_away_is_a_different_hand():
    config = no_smoothing(hold_frames=0)
    timeline = [[detection("Left", center=(0.8, 0.6))], [detection("Right", mirror=True, center=(0.2, 0.6))]]
    outs = run(HandTracker(config), timeline)
    assert outs[1].right is not None and outs[1].left is None


def test_duplicate_labels_resolved_by_continuity():
    config = no_smoothing()
    first = [user_left(center=(0.7, 0.6)), user_right(center=(0.3, 0.6))]
    both_left = [detection("Left", center=(0.31, 0.6)), detection("Left", score=0.99, center=(0.69, 0.6))]
    outs = run(HandTracker(config), [first, both_left])
    assert outs[1].left.wrist.normalized[0] == pytest.approx(0.69, abs=1e-6)
    assert outs[1].right.wrist.normalized[0] == pytest.approx(0.31, abs=1e-6)
    assert outs[1].right.side is HandSide.RIGHT and outs[1].right.index_tip.id is FingertipId.RIGHT_INDEX


def test_duplicate_labels_without_history_use_score():
    dets = [detection("Right", score=0.6, center=(0.7, 0.6)), detection("Right", score=0.9, center=(0.3, 0.6))]
    out = run(HandTracker(no_smoothing()), [dets])[0]
    assert out.right.handedness_score == pytest.approx(0.9)
    assert out.left.handedness_score == pytest.approx(0.6)


def test_distinct_labels_are_trusted_when_hands_cross():
    # Hands swap image sides over a few frames (crossed wrists); labels stay correct.
    timeline = [[user_left(center=(0.5 + d, 0.6)), user_right(center=(0.5 - d, 0.6))] for d in (0.2, 0.1, 0.0, -0.1, -0.2)]
    outs = run(HandTracker(no_smoothing()), timeline)
    assert outs[-1].left.wrist.normalized[0] == pytest.approx(0.3, abs=1e-6)
    assert outs[-1].right.wrist.normalized[0] == pytest.approx(0.7, abs=1e-6)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_identity_kept_for_any_orientation(rotation):
    timeline = [[user_left(rotation_deg=rotation), user_right(rotation_deg=-rotation)]] * 3
    out = run(HandTracker(), timeline)[-1]
    assert out.left.side is HandSide.LEFT and out.right.side is HandSide.RIGHT


# =============================================================== smoothing
def test_tracker_smoothing_reduces_fingertip_jitter():
    rng = np.random.default_rng(3)
    base = user_left()
    timeline = []
    for _ in range(120):
        det = user_left()
        det.landmarks = base.landmarks + rng.normal(0, 0.003, size=base.landmarks.shape).astype(np.float32)
        timeline.append([det])
    outs = run(HandTracker(SmoothingConfig(method="one_euro")), timeline)
    smoothed = np.array([o.left.index_tip.pixel for o in outs[20:]])
    raw = np.array([o.raw_left.index_tip.pixel for o in outs[20:]])
    assert smoothed.std(axis=0).mean() < raw.std(axis=0).mean() / 2


def test_large_jump_restarts_filter():
    timeline = [[user_left(center=(0.8, 0.6))]] * 5 + [[user_left(center=(0.2, 0.6))]]
    outs = run(HandTracker(SmoothingConfig(jump_reset_distance=0.25)), timeline)
    assert outs[-1].left.wrist.normalized[0] == pytest.approx(0.2, abs=1e-6)


def test_update_config_switches_method():
    tracker = HandTracker(SmoothingConfig(method="one_euro"))
    tracker.update_config(SmoothingConfig(method="none"))
    run(tracker, [[user_left(center=(0.7, 0.6))]])
    out = tracker.update(hands(user_left(center=(0.72, 0.6))), DT, FRAME)
    assert out.left.wrist.normalized[0] == pytest.approx(0.72, abs=1e-6)


def test_reset_forgets_tracks():
    tracker = HandTracker()
    run(tracker, [[user_left()]])
    tracker.reset()
    assert tracker.update([], 1000, FRAME).left is None
    assert tracker.frames_processed == 1


# ================================================================== states
def status_for(out, **kwargs):
    return evaluate_status(initialized=True, left=out.left, right=out.right,
                           fingertips=extract_fingertips(out.left, out.right),
                           recently_lost=out.recently_lost, **kwargs)


def test_state_initializing():
    tips = extract_fingertips(None, None)
    assert evaluate_status(initialized=False, left=None, right=None, fingertips=tips).state is TrackingState.INITIALIZING


def test_state_no_one_both_hands():
    tracker = HandTracker()
    assert status_for(tracker.update([], 0, FRAME)).state is TrackingState.NO_HANDS
    one = status_for(tracker.update(hands(user_left()), DT, FRAME), selected=QUAD)
    assert one.state is TrackingState.ONE_HAND_DETECTED and one.hands_detected == 1
    both = status_for(tracker.update(hands(user_left(), user_right()), 2 * DT, FRAME))
    assert both.state is TrackingState.BOTH_HANDS_DETECTED and both.hands_detected == 2


def test_state_fingertips_and_quadrilateral():
    out = run(HandTracker(), [[user_left(), user_right()]])[0]
    assert status_for(out, selected=QUAD).state is TrackingState.FINGERTIPS_AVAILABLE
    valid = status_for(out, selected=QUAD, quadrilateral_enabled=True, quadrilateral_valid=True)
    assert valid.state is TrackingState.QUADRILATERAL_VALID and valid.quadrilateral_valid
    invalid = status_for(out, selected=QUAD, quadrilateral_enabled=True, quadrilateral_valid=False,
                         quadrilateral_issue="too small")
    assert invalid.state is TrackingState.QUADRILATERAL_INVALID and not invalid.quadrilateral_valid
    assert "too small" in invalid.message


def test_state_tracking_lost_has_priority_and_flags_are_detailed():
    config = no_smoothing(hold_frames=2, hold_ms=1000)
    outs = run(HandTracker(config), [[user_left(), user_right()], [user_right()]])
    status = status_for(outs[1], selected=QUAD, quadrilateral_enabled=True, quadrilateral_valid=True)
    assert status.state is TrackingState.TRACKING_LOST
    assert status.left_status is PointStatus.HELD and status.right_status is PointStatus.FRESH
    assert status.hands_detected == 1 and status.left_available and status.right_available
    assert "left" in status.message


def test_selected_fingertip_missing_is_reported():
    out = run(HandTracker(), [[user_left()]])[0]
    status = status_for(out, selected=QUAD)
    assert not status.selected_fingertips_available
    assert FingertipId.LEFT_INDEX in status.fingertips_available
    assert FingertipId.RIGHT_INDEX not in status.fingertips_available


def test_all_landmarks_available_flag():
    inside = status_for(run(HandTracker(), [[user_left()]])[0])
    assert inside.all_landmarks_available
    partly_out = status_for(run(HandTracker(), [[user_left(center=(0.7, 0.1), size=0.4)]])[0])
    assert not partly_out.all_landmarks_available
