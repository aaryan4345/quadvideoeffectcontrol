"""Selection mask, region extraction and perspective tests (synthetic images)."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest

from hand_tracking import (
    ConfigurationError,
    InvalidFrameError,
    SelectionConfig,
    build_quadrilateral,
    create_mask,
    extract_region,
    make_selection,
    map_points,
    perspective_matrix,
    warp_to_rectangle,
)
from hand_tracking.geometry.perspective_transform import default_output_size

W, H = 640, 480
SQUARE = np.array([(100, 100), (300, 100), (300, 300), (100, 300)], dtype=float)


def gradient_image(width=W, height=H):
    """Every pixel has a unique (B, G) pair so moved pixels are detectable."""
    yy, xx = np.mgrid[0:height, 0:width]
    return np.dstack([(xx % 256), (yy % 256), ((xx // 256) * 64 + (yy // 256) * 16)]).astype(np.uint8)


def brute_force_mask(vertices, width=W, height=H):
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = xx + 0.5, yy + 0.5
    inside = np.zeros((height, width), bool)
    n = len(vertices)
    for i in range(n):
        a, b = vertices[i], vertices[(i + 1) % n]
        crosses = ((a[1] <= cy) & (cy < b[1])) | ((b[1] <= cy) & (cy < a[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a[0] + (cy - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        inside ^= crosses & (cx < x)
    return inside


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


# ===================================================================== mask
def test_square_mask_is_exact():
    mask = create_mask((W, H), SQUARE)
    assert mask.shape == (H, W) and mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}
    assert int((mask > 0).sum()) == 200 * 200
    assert mask[100, 100] == 255 and mask[299, 299] == 255
    assert mask[99, 150] == 0 and mask[300, 150] == 0 and mask[150, 300] == 0


@pytest.mark.parametrize("seed", range(10))
def test_mask_matches_pixel_centre_rule(seed):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-50, 700, size=(4, 2))
    quad = build_quadrilateral(pts, None, None)
    if quad.vertices is None:
        return
    np.testing.assert_array_equal(create_mask((W, H), quad.vertices) > 0, brute_force_mask(quad.vertices))


def test_mask_area_close_to_polygon_area():
    diamond = np.array([(320, 40), (600, 240), (320, 440), (40, 240)], dtype=float)
    quad = build_quadrilateral(diamond, (W, H))
    count = int((create_mask((W, H), quad.vertices) > 0).sum())
    assert abs(count - quad.area) / quad.area < 0.01


def test_mask_clips_out_of_frame_polygon():
    big = np.array([(-100, -100), (W + 100, -100), (W + 100, H + 100), (-100, H + 100)], dtype=float)
    assert int((create_mask((W, H), big) > 0).sum()) == W * H
    outside = np.array([(-300, -300), (-100, -300), (-100, -100), (-300, -100)], dtype=float)
    assert not create_mask((W, H), outside).any()


def test_mask_rejects_bad_vertices():
    with pytest.raises(ValueError):
        create_mask((W, H), np.zeros((2, 2)))


# =============================================================== extraction
def test_extraction_copies_exact_pixels_with_transparency():
    frame = gradient_image()
    region, rect = extract_region(frame, SQUARE)
    assert rect == (100, 100, 200, 200)
    assert region.shape == (200, 200, 4) and region.dtype == np.uint8
    np.testing.assert_array_equal(region[..., :3], frame[100:300, 100:300])
    assert (region[..., 3] == 255).all()


def test_extraction_transparent_outside_and_aligned():
    frame = gradient_image()
    diamond = build_quadrilateral([(320, 40), (600, 240), (320, 440), (40, 240)], (W, H)).vertices
    region, (x, y, w, h) = extract_region(frame, diamond)
    alpha = region[..., 3]
    expected = brute_force_mask(diamond)[y:y + h, x:x + w]
    np.testing.assert_array_equal(alpha > 0, expected)
    inside = alpha == 255
    np.testing.assert_array_equal(region[..., :3][inside], frame[y:y + h, x:x + w][inside])
    assert (region[..., :3][~inside] == 0).all()  # no colour leaks into transparent pixels


def test_extraction_partly_outside_frame():
    frame = gradient_image()
    pts = np.array([(-50, 380), (200, 380), (200, 600), (-50, 600)], dtype=float)
    region, rect = extract_region(frame, pts)
    assert rect == (0, 380, 200, 100)
    assert region.shape == (100, 200, 4)


def test_extraction_entirely_outside_frame():
    frame = gradient_image()
    region, rect = extract_region(frame, np.array([(-300, -300), (-100, -300), (-100, -100), (-300, -100)], float))
    assert rect[2] == 0 or rect[3] == 0
    assert region.size == 0


def test_extraction_rejects_bad_frames():
    with pytest.raises(InvalidFrameError):
        extract_region(np.zeros((H, W), np.uint8), SQUARE)


# ============================================================== perspective
def test_axis_aligned_rectangle_warps_to_exact_copy():
    frame = gradient_image()
    rect = np.array([(100, 100), (300, 100), (300, 250), (100, 250)], dtype=float)
    warped, matrix = warp_to_rectangle(frame, rect)
    assert warped.shape == (150, 200, 3)
    np.testing.assert_array_equal(warped, frame[100:250, 100:300])


def test_perspective_recovers_known_distortion():
    # Draw a flat "card" with a known pattern, project it with a known perspective,
    # then check that warping the projected corners recovers the card.
    card = np.zeros((200, 300, 3), np.uint8)
    card[:] = (40, 40, 40)
    cv2.rectangle(card, (20, 20), (120, 90), (0, 0, 255), -1)
    cv2.circle(card, (220, 140), 40, (0, 255, 0), -1)
    cv2.putText(card, "HI", (40, 170), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 5)
    corners = np.array([(150, 90), (470, 120), (440, 390), (120, 350)], dtype=float)
    to_frame = perspective_matrix(corners, (300, 200))
    frame = cv2.warpPerspective(card, np.linalg.inv(to_frame), (W, H), flags=cv2.INTER_LINEAR)
    quad = build_quadrilateral(corners, (W, H))
    warped, _ = warp_to_rectangle(frame, quad.vertices, (300, 200))
    diff = np.abs(warped[10:-10, 10:-10].astype(int) - card[10:-10, 10:-10].astype(int))
    assert diff.mean() < 8  # resampling twice blurs edges slightly; content matches


def test_matrix_maps_vertices_to_output_corners_and_back():
    quad = build_quadrilateral([(150, 90), (470, 120), (440, 390), (120, 350)], (W, H))
    _, matrix = warp_to_rectangle(gradient_image(), quad.vertices, (320, 240))
    mapped = map_points(matrix, quad.vertices)
    np.testing.assert_allclose(mapped, [(0, 0), (320, 0), (320, 240), (0, 240)], atol=1e-6)
    back = map_points(np.linalg.inv(matrix), mapped)
    np.testing.assert_allclose(back, quad.vertices, atol=1e-6)


def test_default_output_size_from_edges_and_cap():
    assert default_output_size(np.array([(0, 0), (400, 0), (400, 100), (0, 100)], float)) == (400, 100)
    assert default_output_size(np.array([(0, 0), (4000, 0), (4000, 1000), (0, 1000)], float), max_side=1000) == (1000, 250)


def test_warp_outside_frame_is_black():
    frame = np.full((H, W, 3), 200, np.uint8)
    warped, _ = warp_to_rectangle(frame, np.array([(-100, 0), (100, 0), (100, 100), (-100, 100)], float))
    assert (warped[:, :90] == 0).all() and (warped[:, 110:] == 200).all()


# ========================================================== make_selection
def test_make_selection_respects_flags():
    frame = gradient_image()
    quad = build_quadrilateral(SQUARE, (W, H))
    assert make_selection(frame, quad, SelectionConfig()) is None  # nothing requested
    only_mask = make_selection(frame, quad, SelectionConfig(mask=True))
    assert only_mask.mask is not None and only_mask.region_bgra is None and only_mask.warped is None
    everything = make_selection(frame, quad, SelectionConfig(mask=True, extract_region=True, perspective=True,
                                                            perspective_size=(100, 100)))
    assert everything.region_bgra.shape == (200, 200, 4)
    assert everything.warped.shape == (100, 100, 3)
    assert everything.bounding_rect == (100, 100, 200, 200)
    assert everything.warp_matrix.shape == (3, 3)


def test_make_selection_none_for_invalid_quad():
    frame = gradient_image()
    small = build_quadrilateral([(10, 10), (12, 10), (12, 12), (10, 12)], (W, H))
    assert make_selection(frame, small, SelectionConfig(mask=True)) is None


def test_original_frame_never_modified_and_outputs_independent():
    frame = gradient_image()
    before = digest(frame)
    quad = build_quadrilateral([(150, 90), (470, 120), (440, 390), (120, 350)], (W, H))
    sel = make_selection(frame, quad, SelectionConfig(mask=True, extract_region=True, perspective=True))
    assert digest(frame) == before
    for array in (sel.mask, sel.region_bgra, sel.warped):
        assert not np.shares_memory(array, frame)
        with pytest.raises(ValueError):
            array.flat[0] = 1  # read-only


def test_mask_region_and_frame_coordinates_agree():
    frame = gradient_image()
    quad = build_quadrilateral([(150, 90), (470, 120), (440, 390), (120, 350)], (W, H))
    sel = make_selection(frame, quad, SelectionConfig(mask=True, extract_region=True))
    x, y, w, h = sel.bounding_rect
    np.testing.assert_array_equal(sel.mask[y:y + h, x:x + w], sel.region_bgra[..., 3])
    assert not sel.mask[:y].any() and not sel.mask[y + h:].any()
    assert not sel.mask[:, :x].any() and not sel.mask[:, x + w:].any()


def test_selection_config_validation():
    with pytest.raises(ConfigurationError):
        SelectionConfig(perspective_size=(0, 10))
    with pytest.raises(ConfigurationError):
        SelectionConfig(perspective_max_side=0)
    assert SelectionConfig(perspective_size=[64, 32]).perspective_size == (64, 32)
