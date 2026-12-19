"""Landmark naming, hand assignment and fingertip identification tests (synthetic data)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from hand_tracking import (
    Finger,
    Fingertip,
    FingertipId,
    HandSide,
    LandmarkName,
    LandmarkProcessor,
    PointStatus,
    extract_fingertips,
)
from hand_tracking.detection import build_hand, label_to_side, select_points
from tests.fakes import detection, user_left, user_right

FRAME = (1280, 720)
TIP_IDS = {Finger.THUMB: 4, Finger.INDEX: 8, Finger.MIDDLE: 12, Finger.RING: 16, Finger.PINKY: 20}


def process(*detections, mirrored=False):
    processor = LandmarkProcessor(input_is_mirrored=mirrored)
    return processor.assign(processor.process(list(detections), FRAME))


# --------------------------------------------------------------- identities
def test_landmark_names_match_ids():
    assert len(LandmarkName) == 21
    assert [int(n) for n in LandmarkName] == list(range(21))
    assert LandmarkName.INDEX_TIP == 8 and LandmarkName.PINKY_MCP == 17


def test_fingertip_ids_are_ten_and_unique():
    assert len(FingertipId) == 10
    assert len({(f.side, f.finger) for f in FingertipId}) == 10
    for f in FingertipId:
        assert f.landmark_id == TIP_IDS[f.finger]
        assert FingertipId.of(f.side, f.finger) is f


@pytest.mark.parametrize("label, mirrored, expected", [
    ("Left", False, HandSide.LEFT), ("Right", False, HandSide.RIGHT),
    ("Left", True, HandSide.RIGHT), ("Right", True, HandSide.LEFT),
    ("left", False, HandSide.LEFT), ("Unknown", False, None),
])
def test_label_to_side(label, mirrored, expected):
    assert label_to_side(label, mirrored) is expected


# ------------------------------------------------------------- hand counts
def test_both_hands():
    result = process(user_left(), user_right())
    assert result.left.side is HandSide.LEFT and result.right.side is HandSide.RIGHT
    assert result.unassigned == ()


def test_only_left_hand():
    result = process(user_left())
    assert result.left is not None and result.right is None


def test_only_right_hand():
    result = process(user_right())
    assert result.left is None and result.right is not None


def test_no_hands():
    result = process()
    assert result.left is None and result.right is None
    tips = extract_fingertips(result.left, result.right)
    assert len(tips) == 10 and all(t.status is PointStatus.LOST for t in tips.values())


def test_detection_order_does_not_matter():
    a = process(user_left(), user_right())
    b = process(user_right(), user_left())
    assert a.left.wrist.pixel == b.left.wrist.pixel and a.right.wrist.pixel == b.right.wrist.pixel


def test_unknown_label_is_skipped():
    result = process(detection("Unknown"), user_right())
    assert result.left is None and result.right is not None


def test_duplicate_labels_keep_higher_score():
    weaker = detection("Left", score=0.6, center=(0.3, 0.6))
    stronger = detection("Left", score=0.9, center=(0.7, 0.6))
    result = process(weaker, stronger)
    assert result.left.handedness_score == pytest.approx(0.9)
    assert result.right is None
    assert len(result.unassigned) == 1 and result.unassigned[0].handedness_score == pytest.approx(0.6)


# ------------------------------------------------------ landmarks per hand
def test_all_21_landmarks_available_per_hand():
    result = process(user_left(), user_right())
    for hand in (result.left, result.right):
        assert len(hand.landmarks) == 21
        assert [lm.id for lm in hand.landmarks] == list(range(21))
        assert all(lm.name == LandmarkName(lm.id) for lm in hand.landmarks)
        assert hand.landmark(LandmarkName.WRIST) is hand.landmarks[0]
        assert hand.landmark(8) is hand.landmarks[8]


def test_landmarks_of_two_hands_are_not_mixed():
    left_det, right_det = user_left(), user_right()
    result = process(right_det, left_det)
    np.testing.assert_allclose([lm.normalized for lm in result.left.landmarks], left_det.landmarks[:, :2], rtol=1e-6)
    np.testing.assert_allclose([lm.normalized for lm in result.right.landmarks], right_det.landmarks[:, :2], rtol=1e-6)


# --------------------------------------------------------------- fingertips
def test_all_ten_fingertips_identified():
    left_det, right_det = user_left(), user_right()
    result = process(left_det, right_det)
    tips = extract_fingertips(result.left, result.right)
    assert list(tips) == list(FingertipId)
    for fid, tip in tips.items():
        source = left_det if fid.side is HandSide.LEFT else right_det
        assert tip.id is fid and tip.side is fid.side and tip.finger is fid.finger
        assert tip.landmark_id == TIP_IDS[fid.finger]
        assert tip.normalized == pytest.approx(tuple(source.landmarks[tip.landmark_id, :2]))
        assert tip.pixel == pytest.approx((tip.normalized[0] * FRAME[0], tip.normalized[1] * FRAME[1]))
        assert tip.status is PointStatus.FRESH and tip.valid
        assert tip.confidence == pytest.approx(0.95)


def test_named_fingertip_shortcuts():
    hand = process(user_left()).left
    assert [hand.thumb_tip, hand.index_tip, hand.middle_tip, hand.ring_tip, hand.pinky_tip] == list(hand.fingertips)
    assert hand.index_tip.id is FingertipId.LEFT_INDEX
    assert hand.fingertip(Finger.RING) is hand.ring_tip
    assert hand.thumb_tip.pixel == hand.landmark(LandmarkName.THUMB_TIP).pixel


def test_missing_hand_fingertips_are_lost_with_no_coordinates():
    result = process(user_left())
    tips = extract_fingertips(result.left, result.right)
    for fid in FingertipId:
        if fid.side is HandSide.RIGHT:
            assert tips[fid].status is PointStatus.LOST and not tips[fid].valid
            assert tips[fid].pixel is None and tips[fid].normalized is None
        else:
            assert tips[fid].valid


def test_extract_rejects_hand_in_wrong_slot():
    left = process(user_left()).left
    with pytest.raises(ValueError):
        extract_fingertips(None, left)


@pytest.mark.parametrize("rotation", [0, 45, 90, 135, 180, 270])
def test_fingertips_follow_landmark_ids_in_any_orientation(rotation):
    det = detection("Right", rotation_deg=rotation)
    hand = process(det).right
    for tip in hand.fingertips:
        assert tip.normalized == pytest.approx(tuple(det.landmarks[tip.landmark_id, :2]))


def test_select_points_for_quadrilateral():
    result = process(user_left(), user_right())
    tips = extract_fingertips(result.left, result.right)
    selection = (FingertipId.LEFT_THUMB, FingertipId.LEFT_INDEX, FingertipId.RIGHT_THUMB, FingertipId.RIGHT_INDEX)
    points = select_points(tips, selection)
    assert points == [tips[f].pixel for f in selection]
    only_left = extract_fingertips(result.left, None)
    assert select_points(only_left, selection)[2:] == [None, None]


# ---------------------------------------------------------- immutability
def test_results_are_immutable():
    hand = process(user_left()).left
    with pytest.raises(dataclasses.FrozenInstanceError):
        hand.side = HandSide.RIGHT
    with pytest.raises(dataclasses.FrozenInstanceError):
        hand.index_tip.pixel = (0, 0)
    with pytest.raises(ValueError):
        hand.world_landmarks[0, 0] = 1.0  # read-only array


def test_world_landmarks_are_copied():
    det = user_left()
    hand = process(det).left
    det.world_landmarks[0, 0] = 99.0
    assert hand.world_landmarks[0, 0] == 0.0


def test_build_hand_validates_input():
    with pytest.raises(ValueError):
        build_hand(HandSide.LEFT, 0.9, np.zeros((20, 3)), FRAME)
    with pytest.raises(ValueError):
        build_hand(HandSide.LEFT, 0.9, np.zeros((21, 3)), (0, 720))


def test_lost_fingertip_factory():
    tip = Fingertip.lost(FingertipId.RIGHT_PINKY)
    assert tip.status is PointStatus.LOST and tip.pixel is None and not tip.valid
