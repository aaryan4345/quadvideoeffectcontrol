"""Layered drawing of a ``FrameResult``. Never draws on the input frame.

Example::

    from hand_tracking import Renderer, RenderConfig

    renderer = Renderer(RenderConfig(mirror_display=True))
    picture = renderer.render(frame, result)   # new image; `frame` is unchanged

With ``mirror_display=True`` the frame is flipped like a selfie view and every
drawn point is moved to ``x -> W - x``, so drawings line up and text stays
readable. Coordinates in the ``FrameResult`` are not changed.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from hand_tracking.core.exceptions import ConfigurationError
from hand_tracking.core.frames import validate_frame
from hand_tracking.core.models import FrameResult, Hand, HandSide, PointStatus
from hand_tracking.visualization.effects import apply_effect, effect_names

Color = tuple[int, int, int]

# MediaPipe hand skeleton (pairs of landmark ids).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

_SHORT_FINGER = {"thumb": "Th", "index": "In", "middle": "Mi", "ring": "Ri", "pinky": "Pi"}


@dataclass(frozen=True)
class RenderConfig:
    """Which layers to draw and how. Colours are given as (B, G, R).

    Attributes:
        landmarks, connections, fingertips: hand drawing layers.
        fingertip_labels: short names such as ``L-In`` next to each fingertip.
        coordinates: pixel coordinates (in the processed frame) next to each fingertip.
        quadrilateral_outline / quadrilateral_fill: valid quad outline and
            translucent fill (``fill_alpha``). An invalid quad is drawn dashed
            red with the reason and never filled.
        effect: restyle the inside of a valid quadrilateral with a video effect
            (one of ``effect_names()``, e.g. ``"grayscale"``, ``"cartoon"``,
            ``"pencil"``). ``"none"`` (default) leaves the picture as it is.
            While an effect is on, the translucent fill is not drawn over it.
        status_text: the headline state and message (top bar).
        performance: FPS and timings (bottom-left).
        mirror_display: flip like a selfie view (drawings follow).
        color_order: ``"bgr"`` (OpenCV) or ``"rgb"`` — the order of the frames
            you pass in; colours are converted so they look the same.
    """

    landmarks: bool = True
    connections: bool = True
    fingertips: bool = True
    fingertip_labels: bool = False
    coordinates: bool = False
    quadrilateral_outline: bool = True
    quadrilateral_fill: bool = True
    fill_alpha: float = 0.25
    effect: str = "none"
    status_text: bool = True
    performance: bool = True
    mirror_display: bool = False
    color_order: Literal["bgr", "rgb"] = "bgr"
    left_color: Color = (0, 140, 255)     # orange
    right_color: Color = (255, 160, 0)    # light blue
    valid_color: Color = (0, 220, 0)
    invalid_color: Color = (0, 0, 255)
    line_thickness: int = 2
    font_scale: float = 0.55

    def __post_init__(self) -> None:
        if not 0.0 <= self.fill_alpha <= 1.0:
            raise ConfigurationError(f"fill_alpha must be in [0, 1], got {self.fill_alpha!r}")
        if self.effect not in effect_names():
            raise ConfigurationError(
                f"effect must be one of {', '.join(effect_names())}; got {self.effect!r}")
        if self.color_order not in ("bgr", "rgb"):
            raise ConfigurationError(f"color_order must be 'bgr' or 'rgb', got {self.color_order!r}")
        if not isinstance(self.line_thickness, int) or self.line_thickness < 1:
            raise ConfigurationError(f"line_thickness must be an integer >= 1, got {self.line_thickness!r}")
        if self.font_scale <= 0:
            raise ConfigurationError(f"font_scale must be positive, got {self.font_scale!r}")
        for name in ("left_color", "right_color", "valid_color", "invalid_color"):
            value = tuple(getattr(self, name))
            if len(value) != 3 or not all(isinstance(v, int) and 0 <= v <= 255 for v in value):
                raise ConfigurationError(f"{name} must be three integers 0-255, got {getattr(self, name)!r}")
            object.__setattr__(self, name, value)


def _dashed_polygon(image: np.ndarray, points: np.ndarray, color: Color, thickness: int, dash: int = 12) -> None:
    n = len(points)
    for i in range(n):
        a, b = points[i].astype(float), points[(i + 1) % n].astype(float)
        length = float(np.linalg.norm(b - a))
        if length == 0:
            continue
        steps = max(1, int(length // dash))
        for k in range(0, steps, 2):
            p = a + (b - a) * (k / steps)
            q = a + (b - a) * (min(k + 1, steps) / steps)
            cv2.line(image, (round(p[0]), round(p[1])), (round(q[0]), round(q[1])), color, thickness, cv2.LINE_AA)


class Renderer:
    """Draw a ``FrameResult`` onto a copy of its frame."""

    def __init__(self, config: RenderConfig | None = None) -> None:
        self.config = config or RenderConfig()

    def update_config(self, **changes) -> None:
        """Change layers live, e.g. ``renderer.update_config(fingertip_labels=True)``."""
        self.config = dataclasses.replace(self.config, **changes)

    # ------------------------------------------------------------ helpers
    def _color(self, bgr: Color) -> Color:
        return bgr[::-1] if self.config.color_order == "rgb" else bgr

    def _pt(self, point, width: int) -> tuple[int, int]:
        x, y = float(point[0]), float(point[1])
        if self.config.mirror_display:
            x = width - x
        return (math.floor(x), math.floor(y))

    def _text(self, image, text, origin, color=(255, 255, 255), scale=None, thickness=1) -> None:
        scale = self.config.font_scale if scale is None else scale
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, self._color(color), thickness, cv2.LINE_AA)

    # ------------------------------------------------------------ render
    def render(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Return a new image with the enabled layers drawn. ``frame`` is not modified."""
        validate_frame(frame)
        cfg = self.config
        canvas = cv2.flip(frame, 1) if cfg.mirror_display else frame.copy()
        width = canvas.shape[1]
        thickness = cfg.line_thickness

        quad = result.quadrilateral
        if quad is not None and quad.vertices is not None:
            poly = np.array([self._pt(v, width) for v in quad.vertices], np.int32)
            if quad.valid:
                if cfg.effect != "none":
                    self._draw_effect(canvas, poly)
                elif cfg.quadrilateral_fill and cfg.fill_alpha > 0:
                    overlay = canvas.copy()
                    cv2.fillPoly(overlay, [poly], self._color(cfg.valid_color), cv2.LINE_AA)
                    cv2.addWeighted(overlay, cfg.fill_alpha, canvas, 1 - cfg.fill_alpha, 0, dst=canvas)
                if cfg.quadrilateral_outline:
                    cv2.polylines(canvas, [poly], True, self._color(cfg.valid_color), thickness + 1, cv2.LINE_AA)
            elif cfg.quadrilateral_outline:
                _dashed_polygon(canvas, poly, self._color(cfg.invalid_color), thickness)
                top = poly[np.argmin(poly[:, 1])]
                self._text(canvas, quad.message, (int(top[0]) - 40, max(20, int(top[1]) - 12)), cfg.invalid_color)

        for hand in result.hands:
            self._draw_hand(canvas, hand, width)

        if cfg.fingertips or cfg.fingertip_labels or cfg.coordinates:
            for fid, tip in result.fingertips.items():
                if not tip.valid:
                    continue
                color = self._color(cfg.left_color if fid.side is HandSide.LEFT else cfg.right_color)
                p = self._pt(tip.pixel, width)
                if cfg.fingertips:
                    radius = 7 if tip.status is PointStatus.FRESH else 5
                    cv2.circle(canvas, p, radius, color, -1, cv2.LINE_AA)
                    cv2.circle(canvas, p, radius, (255, 255, 255), 1, cv2.LINE_AA)
                label = []
                if cfg.fingertip_labels:
                    label.append(f"{fid.side.value[0].upper()}-{_SHORT_FINGER[fid.finger.value]}")
                if cfg.coordinates:
                    label.append(f"({tip.pixel[0]:.0f},{tip.pixel[1]:.0f})")
                if label:
                    self._text(canvas, " ".join(label), (p[0] + 9, p[1] - 9), scale=cfg.font_scale * 0.8)

        if cfg.status_text:
            bar_h = int(34 * cfg.font_scale / 0.55)
            cv2.rectangle(canvas, (0, 0), (width, bar_h), (0, 0, 0), -1)
            state = result.status.state
            color = cfg.valid_color if state.name == "QUADRILATERAL_VALID" else (
                cfg.invalid_color if state.name in ("QUADRILATERAL_INVALID", "TRACKING_LOST") else (255, 255, 255))
            self._text(canvas, f"{state.name}: {result.status.message}", (10, int(bar_h * 0.7)), color)
        if cfg.performance:
            t = result.timings
            fps = f"{t.fps:.1f}" if t.fps else "-"
            lines = [f"FPS {fps}", f"total {t.total_ms:.1f} ms", f"detect {t.detection_ms:.1f} ms"]
            y = canvas.shape[0] - 12 - int(22 * cfg.font_scale / 0.55) * (len(lines) - 1)
            for line in lines:
                self._text(canvas, line, (10, y))
                y += int(22 * cfg.font_scale / 0.55)
        return canvas

    def _draw_effect(self, canvas: np.ndarray, poly: np.ndarray) -> None:
        """Replace the inside of ``poly`` with the restyled picture (only its bounding box is processed)."""
        height, width = canvas.shape[:2]
        x, y, w, h = cv2.boundingRect(poly)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        region = canvas[y0:y1, x0:x1]
        rgb = self.config.color_order == "rgb"
        styled = apply_effect(region[..., ::-1] if rgb else region, self.config.effect)
        if rgb:
            styled = styled[..., ::-1]
        mask = np.zeros(region.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly - (x0, y0)], 255)
        cv2.copyTo(np.ascontiguousarray(styled), mask, region)

    def _draw_hand(self, canvas: np.ndarray, hand: Hand, width: int) -> None:
        cfg = self.config
        color = self._color(cfg.left_color if hand.side is HandSide.LEFT else cfg.right_color)
        if hand.status is PointStatus.HELD:
            color = tuple(int(c * 0.5) for c in color)  # dimmed while held
        points = [self._pt(lm.pixel, width) for lm in hand.landmarks]
        if cfg.connections:
            for a, b in HAND_CONNECTIONS:
                cv2.line(canvas, points[a], points[b], color, cfg.line_thickness, cv2.LINE_AA)
        if cfg.landmarks:
            for p in points:
                cv2.circle(canvas, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, p, 3, color, 1, cv2.LINE_AA)
