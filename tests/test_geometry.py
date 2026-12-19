"""Quadrilateral geometry tests (synthetic points; no tracking, no camera)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from hand_tracking import (
    ConfigurationError,
    FingertipId,
    QuadIssue,
    QuadrilateralConfig,
    build_quadrilateral,
    order_vertices,
)
from hand_tracking.geometry.polygon_validation import (
    is_convex,
    is_self_intersecting,
    min_triangle_height,
    segments_intersect,
    signed_area,
)

FRAME = (1280, 720)
SQUARE = [(100, 100), (300, 100), (300, 300), (100, 300)]  # TL, TR, BR, BL


def rotated(points, degrees, center=(640, 360)):
    a = math.radians(degrees)
    cx, cy = center
    return [(cx + (x - cx) * math.cos(a) - (y - cy) * math.sin(a), cy + (x - cx) * math.sin(a) + (y - cy) * math.cos(a))
            for x, y in points]


def is_clockwise_on_screen(vertices):
    return signed_area(np.asarray(vertices)) > 0


# ============================================================ normal shapes
def test_normal_quadrilateral():
    quad = build_quadrilateral(SQUARE, FRAME)
    assert quad.valid and quad.issues == ()
    assert quad.area == pytest.approx(40_000)
    assert quad.is_convex and not quad.input_crossed
    assert quad.vertices.tolist() == [[100, 100], [300, 100], [300, 300], [100, 300]]
    assert quad.bounding_rect == (100, 100, 200, 200)
    assert quad.message == "valid"


@pytest.mark.parametrize("permutation", list(itertools.permutations(range(4))))
def test_any_input_order_gives_the_same_outline(permutation):
    points = [SQUARE[i] for i in permutation]
    quad = build_quadrilateral(points, FRAME)
    assert quad.valid
    assert quad.vertices.tolist() == [[100, 100], [300, 100], [300, 300], [100, 300]]
    # source_order maps each output vertex back to its input point
    assert [points[i] for i in quad.source_order] == [tuple(v) for v in quad.vertices.tolist()]


@pytest.mark.parametrize("degrees", [0, 15, 30, 45, 60, 90, 135, 180, 225, 300])
def test_rotated_quadrilateral(degrees):
    pts = rotated([(500, 250), (800, 270), (780, 480), (520, 460)], degrees)
    quad = build_quadrilateral(pts, FRAME)
    assert quad.valid, quad.message
    assert is_clockwise_on_screen(quad.vertices)
    assert not is_self_intersecting(quad.vertices)
    start = quad.vertices[0]
    assert start.sum() == pytest.approx(min(p[0] + p[1] for p in pts))


def test_crossed_input_order_is_untangled():
    # Order as fingertips might arrive with crossed hands: TL, BR, TR, BL — a "bow-tie".
    points = [(100, 100), (300, 300), (300, 100), (100, 300)]
    assert is_self_intersecting(np.array(points, dtype=float))
    quad = build_quadrilateral(points, FRAME)
    assert quad.input_crossed and quad.valid
    assert not is_self_intersecting(quad.vertices)
    assert quad.area == pytest.approx(40_000)


def test_default_fingertip_layout_is_ordered():
    # Typical "frame" gesture in the un-mirrored image: user's left hand on the image's right.
    left_thumb, left_index = (900, 500), (880, 200)
    right_thumb, right_index = (380, 210), (400, 520)
    quad = build_quadrilateral([left_thumb, left_index, right_thumb, right_index], FRAME)
    assert quad.valid
    assert is_clockwise_on_screen(quad.vertices)
    assert quad.vertices.tolist() == [[380, 210], [880, 200], [900, 500], [400, 520]]
    # Swapping one hand's thumb and index (a different pose) makes the default order cross;
    # ordering still yields the same outline.
    crossed = build_quadrilateral([left_index, left_thumb, right_thumb, right_index], FRAME)
    assert crossed.input_crossed and crossed.valid
    assert crossed.vertices.tolist() == quad.vertices.tolist()


# ========================================================== invalid shapes
def test_missing_points():
    for points in ([None, (1, 1), (2, 2), (3, 3)], [(0, 0), (1, 1), (2, 2), (float("nan"), 3)]):
        quad = build_quadrilateral(points, FRAME)
        assert not quad.valid and quad.issues == (QuadIssue.MISSING_POINTS,)
        assert quad.vertices is None and quad.bounding_rect is None


def test_duplicate_points():
    quad = build_quadrilateral([(100, 100), (102, 101), (300, 300), (100, 300)], FRAME)
    assert not quad.valid and QuadIssue.DUPLICATE_POINTS in quad.issues


def test_exactly_identical_points():
    quad = build_quadrilateral([(100, 100), (100, 100), (300, 300), (100, 300)], FRAME)
    assert not quad.valid and QuadIssue.DUPLICATE_POINTS in quad.issues


def test_all_points_on_a_line_is_degenerate():
    quad = build_quadrilateral([(100, 100), (200, 200), (300, 300), (400, 400)], FRAME)
    assert not quad.valid and QuadIssue.COLLINEAR in quad.issues
    assert quad.area == pytest.approx(0, abs=1e-6)


def test_three_points_nearly_collinear():
    quad = build_quadrilateral([(100, 100), (300, 101), (500, 100), (300, 400)], FRAME)
    assert not quad.valid and QuadIssue.COLLINEAR in quad.issues


def test_non_convex_rejected_by_default_and_allowed_by_config():
    dart = [(100, 100), (400, 100), (250, 150), (250, 400)]  # (250,150) inside triangle of the others
    quad = build_quadrilateral(dart, FRAME)
    assert not quad.valid and quad.issues == (QuadIssue.NON_CONVEX,)
    assert not quad.is_convex and not is_self_intersecting(quad.vertices)
    allowed = build_quadrilateral(dart, FRAME, QuadrilateralConfig(allow_non_convex=True))
    assert allowed.valid and allowed.issues == (QuadIssue.NON_CONVEX,)


def test_self_intersection_check_on_ordered_result_never_fires_for_valid_input():
    rng = np.random.default_rng(7)
    for _ in range(500):
        pts = rng.uniform(0, 1000, size=(4, 2))
        quad = build_quadrilateral(pts, None, QuadrilateralConfig(min_area_px=0, allow_non_convex=True))
        if QuadIssue.DUPLICATE_POINTS not in quad.issues and QuadIssue.COLLINEAR not in quad.issues:
            assert QuadIssue.SELF_INTERSECTING not in quad.issues
            assert not is_self_intersecting(quad.vertices)


def test_small_quadrilateral():
    quad = build_quadrilateral([(100, 100), (115, 100), (115, 115), (100, 115)], FRAME)  # 225 px²
    assert not quad.valid and quad.issues == (QuadIssue.TOO_SMALL,)


def test_area_fraction_threshold():
    cfg = QuadrilateralConfig(min_area_fraction=0.05)  # 5% of 1280x720 = 46,080 px²
    assert not build_quadrilateral(SQUARE, FRAME, cfg).valid  # 40,000 px²
    big = [(100, 100), (400, 100), (400, 300), (100, 300)]  # 60,000 px²
    assert build_quadrilateral(big, FRAME, cfg).valid


def test_large_quadrilateral_filling_the_frame():
    quad = build_quadrilateral([(0, 0), (1280, 0), (1280, 720), (0, 720)], FRAME)
    assert quad.valid and quad.area == pytest.approx(1280 * 720)
    assert quad.bounding_rect == (0, 0, 1280, 720)


def test_points_outside_frame():
    pts = [(-20, 100), (300, 100), (300, 300), (100, 300)]
    quad = build_quadrilateral(pts, FRAME)
    assert not quad.valid and quad.issues == (QuadIssue.OUT_OF_BOUNDS,)
    assert quad.bounding_rect == (0, 100, 300, 200)  # clipped
    allowed = build_quadrilateral(pts, FRAME, QuadrilateralConfig(allow_out_of_bounds=True))
    assert allowed.valid
    assert allowed.vertices.min() == -20  # vertices are never moved


def test_without_frame_size_no_bounds_check():
    quad = build_quadrilateral([(-20, 100), (300, 100), (300, 300), (100, 300)])
    assert quad.valid and quad.bounding_rect == (-20, 100, 320, 200)


def test_multiple_issues_reported_together():
    quad = build_quadrilateral([(-5, -5), (5, -5), (5, 5), (-5, 5)], FRAME)
    assert set(quad.issues) == {QuadIssue.TOO_SMALL, QuadIssue.OUT_OF_BOUNDS}
    assert "too small" in quad.message and "out of bounds" in quad.message


# ============================================================ input types
def test_numpy_input_and_bad_shapes():
    assert build_quadrilateral(np.array(SQUARE, dtype=np.float32), FRAME).valid
    with pytest.raises(ValueError):
        build_quadrilateral([(0, 0), (1, 1), (2, 2)], FRAME)
    with pytest.raises(ValueError):
        build_quadrilateral(np.zeros((5, 2)), FRAME)


def test_result_is_read_only():
    quad = build_quadrilateral(SQUARE, FRAME)
    with pytest.raises(ValueError):
        quad.vertices[0, 0] = 0


def test_order_vertices_directly():
    ordered, source = order_vertices(np.array([(300, 300), (100, 100), (100, 300), (300, 100)], dtype=float))
    assert ordered.tolist() == [[100, 100], [300, 100], [300, 300], [100, 300]]
    assert source == (1, 3, 0, 2)


# ============================================================ config
def test_quad_config_validation():
    with pytest.raises(ConfigurationError):
        QuadrilateralConfig(fingertips=(FingertipId.LEFT_THUMB,) * 4)
    with pytest.raises(ConfigurationError):
        QuadrilateralConfig(fingertips=(FingertipId.LEFT_THUMB, FingertipId.LEFT_INDEX, FingertipId.RIGHT_THUMB))
    with pytest.raises(ConfigurationError):
        QuadrilateralConfig(min_area_px=-1)
    with pytest.raises(ConfigurationError):
        QuadrilateralConfig(min_area_fraction=1.0)


@pytest.mark.parametrize("tips", [
    (FingertipId.LEFT_THUMB, FingertipId.LEFT_MIDDLE, FingertipId.RIGHT_THUMB, FingertipId.RIGHT_MIDDLE),
    (FingertipId.LEFT_INDEX, FingertipId.LEFT_MIDDLE, FingertipId.RIGHT_INDEX, FingertipId.RIGHT_MIDDLE),
    (FingertipId.LEFT_THUMB, FingertipId.LEFT_PINKY, FingertipId.RIGHT_THUMB, FingertipId.RIGHT_PINKY),
    (FingertipId.LEFT_RING, FingertipId.RIGHT_PINKY, FingertipId.LEFT_INDEX, FingertipId.RIGHT_THUMB),
])
def test_other_fingertip_combinations_accepted(tips):
    assert QuadrilateralConfig(fingertips=list(tips)).fingertips == tips


def test_default_fingertips():
    assert QuadrilateralConfig().fingertips == (
        FingertipId.LEFT_THUMB, FingertipId.LEFT_INDEX, FingertipId.RIGHT_THUMB, FingertipId.RIGHT_INDEX)


# ====================================================== low-level helpers
def test_segment_intersection_cases():
    p = np.array
    assert segments_intersect(p([0, 0]), p([2, 2]), p([0, 2]), p([2, 0]))       # X crossing
    assert not segments_intersect(p([0, 0]), p([1, 0]), p([0, 1]), p([1, 1]))   # parallel
    assert segments_intersect(p([0, 0]), p([2, 0]), p([1, 0]), p([1, 1]))       # T touch
    assert not segments_intersect(p([0, 0]), p([1, 0]), p([2, 0]), p([3, 0]))   # collinear, apart


def test_convexity_and_triangle_height():
    assert is_convex(np.array(SQUARE, dtype=float))
    assert not is_convex(np.array([(100, 100), (400, 100), (250, 150), (250, 400)], dtype=float))
    assert min_triangle_height(np.array([(0, 0), (10, 0), (20, 0.5), (5, 10)], dtype=float)) < 1
