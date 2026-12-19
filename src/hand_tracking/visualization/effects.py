"""Video effects: restyle an image (black and white, cartoon, sketch, ...).

Each effect takes a BGR ``uint8`` image and returns a new BGR image of the same
size. The ``Renderer`` uses them to restyle the inside of the quadrilateral
(``RenderConfig(effect="cartoon")``), but they work on any image.

Example::

    from hand_tracking import apply_effect, effect_names

    print(effect_names())                    # ('none', 'grayscale', 'sepia', ...)
    styled = apply_effect(frame, "pencil")   # new image; `frame` is unchanged
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from hand_tracking.core.exceptions import ConfigurationError

EffectFunction = Callable[[np.ndarray], np.ndarray]


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _half(image: np.ndarray) -> np.ndarray:
    """Half-size copy (never smaller than 1 px); heavy filters run on this for speed."""
    h, w = image.shape[:2]
    return cv2.resize(image, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)


def _full(small: np.ndarray, like: np.ndarray) -> np.ndarray:
    h, w = like.shape[:2]
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _sketch_lines(image: np.ndarray) -> np.ndarray:
    """Pencil lines as a grayscale image: white paper, dark strokes ("colour dodge")."""
    gray = _gray(image)
    blurred = cv2.GaussianBlur(gray, (0, 0), 7)
    return cv2.divide(gray, blurred, scale=256)


# ------------------------------------------------------------------ colour
def grayscale(image: np.ndarray) -> np.ndarray:
    return _to_bgr(_gray(image))


_SEPIA = np.array([[0.131, 0.534, 0.272],
                   [0.168, 0.686, 0.349],
                   [0.189, 0.769, 0.393]], np.float32)  # rows: output B, G, R from input B, G, R


def sepia(image: np.ndarray) -> np.ndarray:
    return cv2.transform(image, _SEPIA)


def negative(image: np.ndarray) -> np.ndarray:
    return cv2.bitwise_not(image)


def thermal(image: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(_gray(image), cv2.COLORMAP_INFERNO)


def night_vision(image: np.ndarray) -> np.ndarray:
    gray = cv2.equalizeHist(_gray(image))
    out = np.zeros_like(image)
    out[..., 1] = gray
    out[..., 0] = gray // 5
    out[..., 2] = gray // 5
    out[1::3] = out[1::3] // 2  # scan lines
    return out


def posterize(image: np.ndarray) -> np.ndarray:
    levels = 4
    step = 256 // levels
    return (image // step) * step + step // 2


# ------------------------------------------------------------------ drawing styles
def cartoon(image: np.ndarray) -> np.ndarray:
    small = _half(image)
    for _ in range(2):
        small = cv2.bilateralFilter(small, 7, 60, 60)
    color = posterize_soft(_full(small, image))
    gray = cv2.medianBlur(_gray(image), 5)
    block = 9
    if min(gray.shape) < block:
        return color
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 5)
    return cv2.bitwise_and(color, _to_bgr(edges))


def posterize_soft(image: np.ndarray) -> np.ndarray:
    step = 32
    return (image // step) * step + step // 2


def pencil(image: np.ndarray) -> np.ndarray:
    return _to_bgr(_sketch_lines(image))


def color_pencil(image: np.ndarray) -> np.ndarray:
    lines = _sketch_lines(image).astype(np.uint16)[..., None]
    light = cv2.addWeighted(image, 0.6, np.full_like(image, 255), 0.4, 0)
    return (light.astype(np.uint16) * lines // 255).astype(np.uint8)


def watercolor(image: np.ndarray) -> np.ndarray:
    small = cv2.medianBlur(_half(image), 7) if min(image.shape[:2]) >= 16 else _half(image)
    small = cv2.bilateralFilter(small, 9, 80, 80)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    boosted = hsv[..., 1:].astype(np.uint16) + (30, 15)  # stronger colour, a little brighter
    hsv[..., 1:] = np.minimum(boosted, 255).astype(np.uint8)
    return _full(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), image)


def comic_dots(image: np.ndarray) -> np.ndarray:
    """Black halftone dots on white paper: darker areas get bigger dots."""
    cell = 8
    h, w = image.shape[:2]
    gray = _gray(image)
    coarse = cv2.resize(gray, (max(1, w // cell), max(1, h // cell)), interpolation=cv2.INTER_AREA)
    tone = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    centre = (cell - 1) / 2
    distance = np.hypot(yy % cell - centre, xx % cell - centre)
    radius = (1.0 - tone / 255.0) * cell * 0.75
    return _to_bgr(np.where(distance <= radius, 0, 255).astype(np.uint8))


def neon_edges(image: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(cv2.GaussianBlur(_gray(image), (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = 255
    hsv[..., 2] = 255
    neon = cv2.bitwise_and(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), _to_bgr(edges))
    glow = cv2.GaussianBlur(neon, (0, 0), 4)
    return cv2.add(neon, glow)


def emboss(image: np.ndarray) -> np.ndarray:
    kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32)
    return _to_bgr(cv2.filter2D(_gray(image), -1, kernel, delta=96))


# ------------------------------------------------------------------ distortion
def pixelate(image: np.ndarray) -> np.ndarray:
    block = 14
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), 14)


def glitch(image: np.ndarray) -> np.ndarray:
    """Red and blue pulled apart sideways, with a few shifted bands."""
    h, w = image.shape[:2]
    shift = max(2, w // 50)
    out = image.copy()
    out[..., 0] = np.roll(image[..., 0], -shift, axis=1)
    out[..., 2] = np.roll(image[..., 2], shift, axis=1)
    band = max(1, h // 12)
    for i, start in enumerate(range(band, h, band * 3)):
        out[start:start + band] = np.roll(out[start:start + band], shift * (2 if i % 2 else -2), axis=1)
    return out


def mirror(image: np.ndarray) -> np.ndarray:
    """Left half reflected onto the right half."""
    out = image.copy()
    half = image.shape[1] // 2
    if half:
        out[:, -half:] = image[:, :half][:, ::-1]
    return out


_EFFECTS: dict[str, tuple[str, EffectFunction | None]] = {
    "none": ("None (green fill)", None),
    "grayscale": ("Black & white", grayscale),
    "sepia": ("Sepia (old photo)", sepia),
    "negative": ("Negative", negative),
    "cartoon": ("Cartoon", cartoon),
    "pencil": ("Pencil sketch", pencil),
    "color_pencil": ("Colour pencil", color_pencil),
    "watercolor": ("Watercolour", watercolor),
    "comic_dots": ("Comic dots (halftone)", comic_dots),
    "posterize": ("Poster", posterize),
    "neon_edges": ("Neon outlines", neon_edges),
    "emboss": ("Emboss", emboss),
    "thermal": ("Thermal camera", thermal),
    "night_vision": ("Night vision", night_vision),
    "pixelate": ("Pixelate", pixelate),
    "blur": ("Blur", blur),
    "glitch": ("Glitch", glitch),
    "mirror": ("Mirror", mirror),
}


def effect_names() -> tuple[str, ...]:
    """All effect names, in display order. The first is ``"none"``."""
    return tuple(_EFFECTS)


def effect_label(name: str) -> str:
    """A human-readable label for an effect name, e.g. ``"grayscale"`` -> ``"Black & white"``."""
    _check(name)
    return _EFFECTS[name][0]


def apply_effect(image: np.ndarray, name: str) -> np.ndarray:
    """Return a restyled copy of a BGR ``uint8`` image (same shape). ``image`` is not modified.

    Raises:
        ConfigurationError: ``name`` is not one of ``effect_names()``.
    """
    _check(name)
    function = _EFFECTS[name][1]
    if function is None or image.size == 0:
        return image.copy()
    return np.ascontiguousarray(function(image), dtype=np.uint8)


def _check(name: str) -> None:
    if name not in _EFFECTS:
        raise ConfigurationError(f"unknown effect {name!r}; choose one of {', '.join(_EFFECTS)}")
