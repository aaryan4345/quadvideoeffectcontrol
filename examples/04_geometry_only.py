"""Example 4 — geometry and selection only: no camera, no MediaPipe.

The quadrilateral and selection functions work on any four points and any
image, e.g. corners from a mouse, another detector or a file. This example
draws a test image, selects a tilted "card" in it, and saves the mask, the
transparent cut-out and the flattened (perspective-corrected) card.

Run from the project folder:
    .venv/bin/python examples/04_geometry_only.py
    .venv/bin/python examples/04_geometry_only.py --output some/folder
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hand_tracking import build_quadrilateral, create_mask, extract_region, warp_to_rectangle


def test_image(width: int = 800, height: int = 600) -> np.ndarray:
    """A grey background with a "card" seen at an angle: text is drawn on a flat card,
    which is then projected onto the background like a photo of a tilted card."""
    card = np.full((300, 400, 3), (230, 230, 230), np.uint8)
    cv2.putText(card, "HELLO", (55, 175), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (40, 40, 200), 6)
    corners_in_photo = np.float32([(250, 120), (600, 170), (560, 470), (200, 420)])
    card_corners = np.float32([(0, 0), (400, 0), (400, 300), (0, 300)])
    matrix = cv2.getPerspectiveTransform(card_corners, corners_in_photo)
    image = np.full((height, width, 3), (60, 60, 60), np.uint8)
    cv2.warpPerspective(card, matrix, (width, height), dst=image, borderMode=cv2.BORDER_TRANSPARENT)
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "examples")
    args = parser.parse_args(argv)
    image = test_image()
    height, width = image.shape[:2]

    # Corners in ANY order — they are put in order (clockwise from top-left) for you.
    corners = [(560, 470), (250, 120), (200, 420), (600, 170)]
    quad = build_quadrilateral(corners, frame_size=(width, height))
    print(f"valid={quad.valid} ({quad.message}), area={quad.area:,.0f} px², ordered corners={quad.vertices.tolist()}")
    if not quad.valid:
        return 1

    mask = create_mask((width, height), quad.vertices)            # 255 inside, 0 outside, full frame
    cutout, (x, y, w, h) = extract_region(image, quad.vertices, mask)  # BGRA, transparent outside
    flat, matrix = warp_to_rectangle(image, quad.vertices)         # flattened card + 3x3 matrix

    # A tiny quadrilateral is rejected with a reason instead of an exception:
    tiny = build_quadrilateral([(10, 10), (25, 10), (25, 25), (10, 25)], frame_size=(width, height))
    print(f"tiny quadrilateral: valid={tiny.valid}, reason: {tiny.message}")

    args.output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output / "geometry_input.png"), image)
    cv2.imwrite(str(args.output / "geometry_mask.png"), mask)
    cv2.imwrite(str(args.output / "geometry_cutout.png"), cutout)
    cv2.imwrite(str(args.output / "geometry_perspective.png"), flat)
    print(f"cut-out {w}x{h} at ({x},{y}); flattened card {flat.shape[1]}x{flat.shape[0]}; saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
