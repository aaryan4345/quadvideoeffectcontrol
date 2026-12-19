"""Renderer tests: layers, mirroring, invalid quads and input safety (synthetic results)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from hand_tracking import (
    ConfigurationError,
    EngineConfig,
    FingertipId,
    HandTrackingEngine,
    InvalidFrameError,
    RenderConfig,
    Renderer,
    apply_effect,
    effect_label,
    effect_names,
)
from tests.fakes import FakeHandDetector, user_left, user_right

W, H = 640, 480
NOTHING = RenderConfig(landmarks=False, connections=False, fingertips=False, quadrilateral_outline=False,
                       quadrilateral_fill=False, status_text=False, performance=False)


def result_for(detections, config=None):
    with HandTrackingEngine(config, detector=FakeHandDetector([detections])) as engine:
        return engine.process_frame(black(), 0)


def black():
    return np.zeros((H, W, 3), np.uint8)


def test_input_frame_never_modified_and_new_array_returned():
    frame = black()
    before = hashlib.sha256(frame.tobytes()).hexdigest()
    out = Renderer(RenderConfig(fingertip_labels=True, coordinates=True)).render(frame, result_for([user_left(), user_right()]))
    assert hashlib.sha256(frame.tobytes()).hexdigest() == before
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.shares_memory(out, frame)
    assert out.any()


def test_all_layers_off_returns_plain_copy():
    frame = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    result = result_for([user_left(), user_right()])
    np.testing.assert_array_equal(Renderer(NOTHING).render(frame, result), frame)
    mirrored = Renderer(RenderConfig(**{**NOTHING.__dict__, "mirror_display": True})).render(frame, result)
    np.testing.assert_array_equal(mirrored, frame[:, ::-1])


def test_fingertip_drawn_at_its_pixel_and_mirrored():
    result = result_for([user_left()])
    tip = result.fingertip(FingertipId.LEFT_INDEX)
    x, y = int(tip.pixel[0]), int(tip.pixel[1])
    only_tips = RenderConfig(**{**NOTHING.__dict__, "fingertips": True})
    out = Renderer(only_tips).render(black(), result)
    assert out[y, x].any()
    mirrored = Renderer(RenderConfig(**{**only_tips.__dict__, "mirror_display": True})).render(black(), result)
    assert mirrored[y, W - x - 1].any() or mirrored[y, W - x].any()
    assert not mirrored[y, x].any() or abs(W - 2 * x) < 16  # not at the un-mirrored spot


def test_valid_quad_filled_invalid_quad_not_filled():
    fill_only = RenderConfig(**{**NOTHING.__dict__, "quadrilateral_fill": True, "fill_alpha": 0.5})
    valid = result_for([user_left(), user_right()])
    assert valid.quadrilateral_valid
    centre = valid.quadrilateral.vertices.mean(axis=0).astype(int)
    out = Renderer(fill_only).render(black(), valid)
    assert out[centre[1], centre[0], 1] > 0  # green fill

    tiny = result_for([user_left(center=(0.5, 0.5), size=0.02), user_right(center=(0.5, 0.5), size=0.02)])
    assert tiny.quadrilateral is not None and not tiny.quadrilateral_valid
    assert not Renderer(fill_only).render(black(), tiny).any()
    outline = Renderer(RenderConfig(**{**NOTHING.__dict__, "quadrilateral_outline": True})).render(black(), tiny)
    assert outline[..., 2].any()  # red dashed outline + reason text


def test_rgb_colour_order_swaps_colours():
    only_tips = RenderConfig(**{**NOTHING.__dict__, "fingertips": True})
    result = result_for([user_left()])
    tip = result.fingertip(FingertipId.LEFT_MIDDLE)
    x, y = int(tip.pixel[0]), int(tip.pixel[1])
    bgr = Renderer(only_tips).render(black(), result)[y, x]
    rgb = Renderer(RenderConfig(**{**only_tips.__dict__, "color_order": "rgb"})).render(black(), result)[y, x]
    np.testing.assert_array_equal(bgr, rgb[::-1])


def test_status_and_performance_layers_draw_text():
    result = result_for([])
    status = Renderer(RenderConfig(**{**NOTHING.__dict__, "status_text": True})).render(black(), result)
    assert status[:20].any() and not status[H // 2:].any()
    perf = Renderer(RenderConfig(**{**NOTHING.__dict__, "performance": True})).render(black(), result)
    assert perf[H - 80:, :200].any()


def test_update_config_and_validation():
    renderer = Renderer()
    renderer.update_config(mirror_display=True)
    assert renderer.config.mirror_display
    with pytest.raises(ConfigurationError):
        RenderConfig(fill_alpha=2)
    with pytest.raises(ConfigurationError):
        RenderConfig(left_color=(0, 0, 300))
    with pytest.raises(InvalidFrameError):
        Renderer().render(np.zeros((H, W), np.uint8), result_for([]))


def test_held_hand_drawn_dimmer():
    script = [[user_left()]] + [[]] * 3
    with HandTrackingEngine(EngineConfig(), detector=FakeHandDetector(script)) as engine:
        fresh = engine.process_frame(black(), 0)
        held = engine.process_frame(black(), 33)
    assert held.left_hand is not None and held.left_hand.status.name == "HELD"
    lines = RenderConfig(**{**NOTHING.__dict__, "connections": True})
    bright = Renderer(lines).render(black(), fresh).max()
    dim = Renderer(lines).render(black(), held).max()
    assert dim < bright


def noise():
    return np.random.default_rng(1).integers(0, 256, (H, W, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", effect_names())
def test_every_effect_keeps_shape_and_input(name):
    frame = noise()
    before = frame.copy()
    out = apply_effect(frame, name)
    assert out.shape == frame.shape and out.dtype == np.uint8 and not np.shares_memory(out, frame)
    np.testing.assert_array_equal(frame, before)
    assert effect_label(name)
    if name != "none":
        assert not np.array_equal(out, frame)
    for shape in ((1, 1, 3), (2, 50, 3), (17, 5, 3)):  # tiny regions must not crash
        assert apply_effect(np.zeros(shape, np.uint8), name).shape == shape


def test_effect_changes_only_the_inside_of_a_valid_quad():
    frame = noise()
    valid = result_for([user_left(), user_right()])
    out = Renderer(RenderConfig(**{**NOTHING.__dict__, "effect": "negative"})).render(frame, valid)
    inside = np.zeros((H, W), np.uint8)
    import cv2
    cv2.fillPoly(inside, [np.floor(valid.quadrilateral.vertices).astype(np.int32)], 255)
    core = cv2.erode(inside, np.ones((5, 5), np.uint8)) > 0
    outside = cv2.dilate(inside, np.ones((5, 5), np.uint8)) == 0
    assert core.any()
    np.testing.assert_array_equal(out[core], 255 - frame[core])
    np.testing.assert_array_equal(out[outside], frame[outside])
    # the effect replaces the green fill instead of being tinted by it
    both = RenderConfig(**{**NOTHING.__dict__, "effect": "negative", "quadrilateral_fill": True})
    np.testing.assert_array_equal(Renderer(both).render(frame, valid), out)


def test_effect_follows_mirror_and_skips_invalid_quads():
    frame = noise()
    valid = result_for([user_left(), user_right()])
    plain = RenderConfig(**{**NOTHING.__dict__, "effect": "negative"})
    mirrored = Renderer(RenderConfig(**{**plain.__dict__, "mirror_display": True})).render(frame, valid)
    changed = (mirrored != frame[:, ::-1]).any(axis=2)
    expected = (Renderer(plain).render(frame, valid) != frame).any(axis=2)[:, ::-1]
    assert changed.any() and (changed != expected).mean() < 0.01

    tiny = result_for([user_left(center=(0.5, 0.5), size=0.02), user_right(center=(0.5, 0.5), size=0.02)])
    np.testing.assert_array_equal(Renderer(plain).render(frame, tiny), frame)


def test_effect_with_rgb_frames_matches_bgr():
    frame = noise()
    valid = result_for([user_left(), user_right()])
    sepia = RenderConfig(**{**NOTHING.__dict__, "effect": "sepia"})
    bgr = Renderer(sepia).render(frame, valid)
    rgb = Renderer(RenderConfig(**{**sepia.__dict__, "color_order": "rgb"})).render(frame[..., ::-1].copy(), valid)
    np.testing.assert_array_equal(rgb[..., ::-1], bgr)


def test_unknown_effect_rejected():
    with pytest.raises(ConfigurationError):
        RenderConfig(effect="sparkles")
    with pytest.raises(ConfigurationError):
        apply_effect(black(), "sparkles")
