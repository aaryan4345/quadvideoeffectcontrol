"""Phase 9 live check: quadrilateral from four selected fingertips.

Pipeline: camera -> detector -> landmark processor -> tracker -> select_points
-> build_quadrilateral -> evaluate_status. Mirrored (selfie) display.

Drawn: both hands (thin), the four selected fingertips (large dots), the
quadrilateral outline with corner numbers 1-4 in their computed order, a
transparent green fill when VALID, a red outline with the reason when INVALID.

Keys (click the window first):
  1  both thumbs + both index fingertips (default)
  2  both thumbs + both middle fingertips
  3  both index + both middle fingertips
  4  left thumb, left pinky, right thumb, right pinky
  N  toggle "allow non-convex"
  O  toggle "allow out of bounds"
  Q / Esc  quit and print the report

Things to try: make a frame with your thumbs and index fingers; cross your
hands; touch two selected fingertips together; line three up; push one
fingertip out of view; make a tiny frame.

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/check_quadrilateral.py
"""

from __future__ import annotations

import dataclasses
import sys
import time
from collections import Counter

import cv2
import numpy as np

from hand_tracking import (
    CameraConfig,
    CameraManager,
    DetectionConfig,
    FingertipId as F,
    HandSide,
    HandTracker,
    LandmarkProcessor,
    MediaPipeHandDetector,
    QuadrilateralConfig,
    build_quadrilateral,
    evaluate_status,
    extract_fingertips,
    select_points,
)
from hand_tracking.core.coordinates import mirror_pixel, to_int_point

PRESETS = {
    ord("1"): (F.LEFT_THUMB, F.LEFT_INDEX, F.RIGHT_THUMB, F.RIGHT_INDEX),
    ord("2"): (F.LEFT_THUMB, F.LEFT_MIDDLE, F.RIGHT_THUMB, F.RIGHT_MIDDLE),
    ord("3"): (F.LEFT_INDEX, F.LEFT_MIDDLE, F.RIGHT_INDEX, F.RIGHT_MIDDLE),
    ord("4"): (F.LEFT_THUMB, F.LEFT_PINKY, F.RIGHT_THUMB, F.RIGHT_PINKY),
}
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
COLORS = {HandSide.LEFT: (0, 140, 255), HandSide.RIGHT: (255, 160, 0)}


def main() -> int:
    quad_cfg = QuadrilateralConfig()
    camera = CameraManager(CameraConfig(index=0, width=1280, height=720))
    detector = MediaPipeHandDetector(DetectionConfig(num_hands=2))
    processor, tracker = LandmarkProcessor(), HandTracker()
    camera.open()
    detector.open()

    states: Counter = Counter()
    issues: Counter = Counter()
    crossed_inputs = 0
    quad_ms: list[float] = []
    presets_used = set()
    window = "Quadrilateral check - 1-4 fingertips, N non-convex, O out-of-bounds, Q quit"
    try:
        while True:
            frame = camera.read()
            h, w = frame.image.shape[:2]
            size = (w, h)
            out = tracker.update(processor.process(detector.detect(frame.image, frame.timestamp_ms), size),
                                 frame.timestamp_ms, size)
            tips = extract_fingertips(out.left, out.right)

            t0 = time.perf_counter()
            quad = build_quadrilateral(select_points(tips, quad_cfg.fingertips), size, quad_cfg)
            quad_ms.append((time.perf_counter() - t0) * 1000)
            status = evaluate_status(initialized=True, left=out.left, right=out.right, fingertips=tips,
                                     selected=quad_cfg.fingertips, recently_lost=out.recently_lost,
                                     quadrilateral_enabled=True, quadrilateral_valid=quad.valid,
                                     quadrilateral_issue=quad.message)
            states[status.state.name] += 1
            if status.selected_fingertips_available:
                for issue in quad.issues:
                    issues[issue.name] += 1
                crossed_inputs += quad.input_crossed

            display = cv2.flip(frame.image, 1)
            for hand in (out.left, out.right):
                if hand is None:
                    continue
                pts = [to_int_point(mirror_pixel(lm.pixel, size)) for lm in hand.landmarks]
                for a, b in CONNECTIONS:
                    cv2.line(display, pts[a], pts[b], COLORS[hand.side], 1)
            for fid in quad_cfg.fingertips:
                tip = tips[fid]
                if tip.valid:
                    cv2.circle(display, to_int_point(mirror_pixel(tip.pixel, size)), 10, COLORS[fid.side], -1)

            if quad.vertices is not None:
                poly = np.array([to_int_point(mirror_pixel(tuple(v), size)) for v in quad.vertices], dtype=np.int32)
                if quad.valid:
                    overlay = display.copy()
                    cv2.fillPoly(overlay, [poly], (0, 200, 0))
                    display = cv2.addWeighted(overlay, 0.3, display, 0.7, 0)
                    cv2.polylines(display, [poly], True, (0, 255, 0), 3)
                else:
                    cv2.polylines(display, [poly], True, (0, 0, 255), 2)
                for i, p in enumerate(poly):
                    cv2.putText(display, str(i + 1), (int(p[0]) + 12, int(p[1]) + 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            cv2.rectangle(display, (0, 0), (w, 80), (0, 0, 0), -1)
            color = (0, 255, 0) if quad.valid else (0, 0, 255)
            cv2.putText(display, f"{status.state.name}: {status.message}", (15, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            names = ", ".join(f.name.lower() for f in quad_cfg.fingertips)
            flags = f"non-convex {'ON' if quad_cfg.allow_non_convex else 'off'}, " \
                    f"out-of-bounds {'ON' if quad_cfg.allow_out_of_bounds else 'off'}"
            cv2.putText(display, f"{names} | {flags} | area {quad.area:,.0f} px2", (15, 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in PRESETS:
                quad_cfg = dataclasses.replace(quad_cfg, fingertips=PRESETS[key])
                presets_used.add(chr(key))
            elif key in (ord("n"), ord("N")):
                quad_cfg = dataclasses.replace(quad_cfg, allow_non_convex=not quad_cfg.allow_non_convex)
            elif key in (ord("o"), ord("O")):
                quad_cfg = dataclasses.replace(quad_cfg, allow_out_of_bounds=not quad_cfg.allow_out_of_bounds)
    finally:
        detector.close()
        camera.close()
        cv2.destroyAllWindows()

    print("\n--- Quadrilateral report (copy this back) ---")
    print(f"frames per state: {dict(states)}")
    print(f"issues seen (frames, while the 4 fingertips were available): {dict(issues) or 'none'}")
    print(f"frames where the fingertip order would have crossed (fixed by ordering): {crossed_inputs}")
    print(f"fingertip presets tried: {sorted(presets_used) or ['1 (default only)']}")
    if quad_ms:
        ordered = sorted(quad_ms)
        print(f"build_quadrilateral time: median {ordered[len(ordered) // 2]:.3f} ms, "
              f"95th percentile {ordered[int(len(ordered) * 0.95) - 1]:.3f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
