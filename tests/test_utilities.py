"""Direct tests for small helpers that other tests only exercised indirectly (Phase 13 gap review)."""

from __future__ import annotations

import sys

import cv2
import numpy as np
import pytest

from hand_tracking import SmoothingConfig, build_quadrilateral, create_mask, extract_region
from hand_tracking.camera.camera_manager import resolve_backend
from hand_tracking.core.timing import FpsMeter, now_ms
from hand_tracking.geometry.polygon_validation import all_in_bounds, min_pairwise_distance
from hand_tracking.selection.region_extractor import clipped_bounding_rect
from hand_tracking.selection.selection_mask import polygon_mask_region
from hand_tracking.tracking.smoothing import EmaFilter, OneEuroFilter, PassThroughFilter, make_filter
from tests.test_selection import brute_force_mask


# ------------------------------------------------------------ timing
def test_fps_meter():
    meter = FpsMeter(window=5)
    assert meter.tick(0.0) is None  # one sample: no rate yet
    for t in (100.0, 200.0, 300.0, 400.0):
        fps = meter.tick(t)
    assert fps == pytest.approx(10.0)
    meter.tick(450.0)  # window keeps the last 5: 100..450 -> 4 intervals over 350 ms
    assert meter.fps == pytest.approx(4 * 1000 / 350)
    meter.reset()
    assert meter.fps is None
    with pytest.raises(ValueError):
        FpsMeter(window=1)
    same = FpsMeter()
    same.tick(5.0)
    assert same.tick(5.0) is None  # zero time span: no division by zero
    a = now_ms()
    assert now_ms() >= a


# ------------------------------------------------------------ camera backend
def test_resolve_backend():
    expected = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    assert resolve_backend("auto") == expected
    assert resolve_backend("any") == cv2.CAP_ANY


# ------------------------------------------------------------ smoothing factory
def test_make_filter_follows_method():
    assert isinstance(make_filter(SmoothingConfig()), OneEuroFilter)
    assert isinstance(make_filter(SmoothingConfig(method="ema")), EmaFilter)
    passthrough = make_filter(SmoothingConfig(method="none"))
    assert isinstance(passthrough, PassThroughFilter)
    value = np.array([1.0, 2.0])
    np.testing.assert_array_equal(passthrough(value, 0.0), value)


# ------------------------------------------------------------ geometry helpers
def test_bounds_and_distance_helpers():
    pts = np.array([(0, 0), (640, 0), (640, 480), (0, 480)], float)
    assert all_in_bounds(pts, (640, 480))            # edges count as inside
    assert not all_in_bounds(pts + [0.1, 0], (640, 480))
    assert min_pairwise_distance(pts) == pytest.approx(480)


def test_clipped_bounding_rect():
    v = np.array([(-10.5, 20.2), (100.7, 20.2), (100.7, 900), (-10.5, 900)])
    assert clipped_bounding_rect(v, (640, 480)) == (0, 20, 101, 460)
    outside = np.array([(-50, -50), (-10, -50), (-10, -10), (-50, -10)], float)
    assert clipped_bounding_rect(outside, (640, 480))[2:] == (0, 0)


# ------------------------------------------------------------ Phase 13 optimizations stay exact
@pytest.mark.parametrize("seed", range(25))
def test_optimized_mask_matches_reference_including_edges(seed):
    rng = np.random.default_rng(100 + seed)
    pts = rng.uniform(-300, 950, size=(4, 2))  # often partly left/right/above/below the frame
    quad = build_quadrilateral(pts, None, None)
    if quad.vertices is None:
        return
    np.testing.assert_array_equal(create_mask((640, 480), quad.vertices) > 0, brute_force_mask(quad.vertices))


def test_mask_for_polygon_left_or_right_of_frame_is_empty():
    left = np.array([(-200, 10), (-1, 10), (-1, 400), (-200, 400)], float)
    right = np.array([(641, 10), (900, 10), (900, 400), (641, 400)], float)
    assert not create_mask((640, 480), left).any() and not create_mask((640, 480), right).any()
    sliver = np.array([(639.6, 10), (700, 10), (700, 400), (639.6, 400)], float)  # covers no pixel centre
    assert not create_mask((640, 480), sliver).any()
    edge = np.array([(639.4, 10), (700, 10), (700, 400), (639.4, 400)], float)    # covers column 639
    assert create_mask((640, 480), edge)[10:400, 639].all()


def test_region_mask_matches_full_mask_crop():
    quad = build_quadrilateral([(150, 90), (470, 120), (440, 390), (120, 350)], (640, 480))
    full = create_mask((640, 480), quad.vertices)
    rect = (100, 80, 400, 330)
    x, y, w, h = rect
    np.testing.assert_array_equal(polygon_mask_region(quad.vertices, rect), full[y:y + h, x:x + w])


def test_extract_region_with_given_mask_is_identical_and_checked():
    frame = np.random.default_rng(5).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    quad = build_quadrilateral([(150, 90), (470, 120), (440, 390), (120, 350)], (640, 480))
    mask = create_mask((640, 480), quad.vertices)
    a, rect_a = extract_region(frame, quad.vertices)
    b, rect_b = extract_region(frame, quad.vertices, mask)
    assert rect_a == rect_b and np.array_equal(a, b)
    assert not np.shares_memory(b, mask) and not np.shares_memory(b, frame)
    with pytest.raises(ValueError):
        extract_region(frame, quad.vertices, mask[:100])
