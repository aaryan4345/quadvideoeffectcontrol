"""Example 3 — select part of the image with your fingers and save it.

Make a frame with both thumbs and index fingers. While the quadrilateral is
valid, press S to save:
  * <time>_cutout.png       the selected area with a transparent background
  * <time>_perspective.png  the selected area flattened into a rectangle
into data/examples/ (created if needed; git-ignored).

Run from the project folder:
    .venv/bin/python examples/03_cutout_and_perspective.py
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from hand_tracking import (
    CameraConfig,
    CameraManager,
    EngineConfig,
    HandTrackingEngine,
    RenderConfig,
    Renderer,
    SelectionConfig,
)

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "examples"


def main() -> None:
    # Selection outputs are off by default (they cost time); ask for the two we need.
    config = EngineConfig(selection=SelectionConfig(extract_region=True, perspective=True))
    renderer = Renderer(RenderConfig(mirror_display=True))

    with HandTrackingEngine(config) as engine, CameraManager(CameraConfig()) as camera:
        for frame, result in engine.stream(camera):
            cv2.imshow("Example 3 - frame with your fingers, S to save, Q to quit", renderer.render(frame, result))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                if not result.quadrilateral_valid:
                    # result.quadrilateral.message says why, e.g. "too small" or "missing points"
                    reason = result.quadrilateral.message if result.quadrilateral else "disabled"
                    print(f"Nothing saved: quadrilateral not valid ({reason}).")
                    continue
                OUTPUT.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                selection = result.selection
                cv2.imwrite(str(OUTPUT / f"{stamp}_cutout.png"), selection.region_bgra)  # PNG keeps transparency
                cv2.imwrite(str(OUTPUT / f"{stamp}_perspective.png"), selection.warped)
                x, y, w, h = selection.bounding_rect
                print(f"Saved {stamp}_cutout.png ({w}x{h} at {x},{y}) and {stamp}_perspective.png to {OUTPUT}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
