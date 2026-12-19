"""Coordinate conversion tests."""

from __future__ import annotations

import numpy as np
import pytest

from hand_tracking import (
    HandSide,
    LandmarkProcessor,
    is_in_frame,
    mirror_normalized,
    mirror_pixel,
    normalized_to_pixel,
    pixel_to_normalized,
)
from hand_tracking.core.coordinates import to_int_point
from tests.fakes import detection

FRAME = (1280, 720)


@pytest.mark.parametrize(
    "norm, pixel",
    [((0, 0), (0, 0)), ((1, 1), (1280, 720)), ((0.5, 0.5), (640, 360)), ((0.25, 0.1), (320, 72))],
)
def test_normalized_pixel_round_trip(norm, pixel):
    assert normalized_to_pixel(norm, FRAME) == pytest.approx(pixel)
    assert pixel_to_normalized(pixel, FRAME) == pytest.approx(norm)


def test_pixel_to_normalized_rejects_bad_size():
    with pytest.raises(ValueError):
        pixel_to_normalized((1, 1), (0, 720))


def test_mirroring_is_its_own_inverse():
    p = (0.2, 0.3)
    assert mirror_normalized(p) == pytest.approx((0.8, 0.3))
    assert mirror_normalized(mirror_normalized(p)) == pytest.approx(p)
    q = (100.0, 50.0)
    assert mirror_pixel(q, FRAME) == pytest.approx((1180.0, 50.0))
    assert mirror_pixel(mirror_pixel(q, FRAME), FRAME) == pytest.approx(q)


def test_mirroring_normalized_and_pixel_agree():
    p = (0.37, 0.6)
    a = normalized_to_pixel(mirror_normalized(p), FRAME)
    b = mirror_pixel(normalized_to_pixel(p, FRAME), FRAME)
    assert a == pytest.approx(b)


@pytest.mark.parametrize(
    "point, inside",
    [((0, 0), True), ((1, 1), True), ((0.5, 0.5), True), ((-0.01, 0.5), False), ((0.5, 1.02), False)],
)
def test_in_frame(point, inside):
    assert is_in_frame(point) is inside


def test_to_int_point_floors():
    assert to_int_point((10.9, 0.2)) == (10, 0)
    assert to_int_point((-0.5, 3.0)) == (-1, 3)


def test_hand_pixels_match_frame_size():
    for frame in [(1280, 720), (640, 480), (1920, 1080)]:
        (hand,) = LandmarkProcessor().process([detection(center=(0.5, 0.6))], frame)
        for lm in hand.landmarks:
            assert lm.pixel == pytest.approx((lm.normalized[0] * frame[0], lm.normalized[1] * frame[1]))
        assert hand.frame_size == frame


def test_pixel_coordinates_index_the_right_image_pixel():
    # Put a bright pixel where a landmark is, and check the landmark's pixel finds it.
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    (hand,) = LandmarkProcessor().process([detection(center=(0.4, 0.55))], (1280, 720))
    x, y = to_int_point(hand.index_tip.pixel)
    frame[y, x] = 255
    assert frame[int(hand.index_tip.normalized[1] * 720), int(hand.index_tip.normalized[0] * 1280)].max() == 255


def test_out_of_frame_points_are_kept_and_flagged():
    det = detection(center=(0.5, 0.1), size=0.4)  # fingers extend above the top edge
    (hand,) = LandmarkProcessor().process([det], FRAME)
    above = [lm for lm in hand.landmarks if lm.normalized[1] < 0]
    assert above, "test setup should push some points outside"
    assert all(not lm.in_frame for lm in above)
    assert all(lm.pixel[1] < 0 for lm in above)  # not clamped
    assert not hand.all_landmarks_in_frame
    x, y, w, h = hand.bounding_box
    assert y == 0 and x >= 0 and x + w <= FRAME[0]  # bounding box clipped to frame


def test_z_is_passed_through():
    det = detection(z_step=-0.02)
    (hand,) = LandmarkProcessor().process([det], FRAME)
    assert hand.wrist.z == 0.0
    assert hand.index_tip.z == pytest.approx(det.landmarks[8, 2])


def test_mirrored_input_keeps_coordinates_and_swaps_side():
    det = detection("Left", center=(0.3, 0.6))
    (plain,) = LandmarkProcessor(input_is_mirrored=False).process([det], FRAME)
    (mirrored,) = LandmarkProcessor(input_is_mirrored=True).process([det], FRAME)
    assert plain.side is HandSide.LEFT and mirrored.side is HandSide.RIGHT
    assert [lm.pixel for lm in plain.landmarks] == [lm.pixel for lm in mirrored.landmarks]
    assert mirrored.raw_label == "Left"
