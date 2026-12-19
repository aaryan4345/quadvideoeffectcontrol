"""Phase 7 live check: 21 landmarks per hand, 10 named fingertips, coordinates,
and an experiment on MediaPipe's non-square-image warning.

The window shows a mirrored (selfie) view. Each hand's 21 landmarks and
connections are drawn in the hand's colour (LEFT orange, RIGHT blue), every
fingertip is labelled (e.g. "L index"), and a side panel lists all 10
fingertips with their pixel coordinates in the ORIGINAL (un-mirrored) frame.

Keys (click the window first):
  C  run the non-square comparison for ~3 s: each frame is also detected as a
     square (letterboxed) image; white dots show that result. Keep both hands
     still and visible. Watch whether the coloured or the white dots sit
     better on your fingertips.
  S  save the current un-mirrored frame to tests/data/hands_sample.jpg (stays local)
  Q / Esc  quit and print the report

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/check_fingertips.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from hand_tracking import (
    CameraConfig,
    CameraManager,
    DetectionConfig,
    FingertipId,
    HandSide,
    LandmarkProcessor,
    MediaPipeHandDetector,
    extract_fingertips,
)
from hand_tracking.core.coordinates import mirror_pixel, to_int_point

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
COLORS = {HandSide.LEFT: (0, 140, 255), HandSide.RIGHT: (255, 160, 0)}  # BGR: orange, blue
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "tests" / "data" / "hands_sample.jpg"
COMPARE_FRAMES = 90
PANEL_WIDTH = 360


def letterbox_square(image: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pad to a square with black bars. Returns (square, pad_x, pad_y)."""
    h, w = image.shape[:2]
    side = max(h, w)
    pad_y, pad_x = (side - h) // 2, (side - w) // 2
    square = np.zeros((side, side, 3), dtype=image.dtype)
    square[pad_y:pad_y + h, pad_x:pad_x + w] = image
    return square, pad_x, pad_y


def main() -> int:
    camera = CameraManager(CameraConfig(index=0, width=1280, height=720))
    detector = MediaPipeHandDetector(DetectionConfig(num_hands=2))
    # Comparison uses IMAGE mode for both versions so frame-to-frame tracking
    # does not favour either one.
    cmp_plain = MediaPipeHandDetector(DetectionConfig(num_hands=2, running_mode="image"))
    cmp_square = MediaPipeHandDetector(DetectionConfig(num_hands=2, running_mode="image"))
    processor = LandmarkProcessor(input_is_mirrored=False)
    camera.open()
    for d in (detector, cmp_plain, cmp_square):
        d.open()

    frames = 0
    hands_hist = {0: 0, 1: 0, 2: 0}
    tip_valid = {fid: 0 for fid in FingertipId}
    process_ms: list[float] = []
    compare_left = 0
    diffs: list[float] = []      # mean landmark distance per compared hand, pixels
    tip_diffs: list[float] = []  # fingertip-only distances, pixels
    compared_hands = 0
    saved = False
    window = "Fingertip check - C compare, S save, Q quit"
    try:
        while True:
            frame = camera.read()
            image = frame.image
            height, width = image.shape[:2]

            t0 = time.perf_counter()
            raw = detector.detect(image, frame.timestamp_ms)
            assignment = processor.assign(processor.process(raw, (width, height)))
            tips = extract_fingertips(assignment.left, assignment.right)
            process_ms.append((time.perf_counter() - t0) * 1000)

            frames += 1
            hands = [h for h in (assignment.left, assignment.right) if h is not None]
            hands_hist[len(hands)] += 1
            for fid, tip in tips.items():
                tip_valid[fid] += tip.valid

            display = cv2.flip(image, 1)
            for hand in hands:
                color = COLORS[hand.side]
                pts = [to_int_point(mirror_pixel(lm.pixel, (width, height))) for lm in hand.landmarks]
                for a, b in CONNECTIONS:
                    cv2.line(display, pts[a], pts[b], color, 2)
                for p in pts:
                    cv2.circle(display, p, 3, color, -1)
                for tip in hand.fingertips:
                    p = to_int_point(mirror_pixel(tip.pixel, (width, height)))
                    cv2.circle(display, p, 8, color, 2)
                    label = f"{'L' if tip.side is HandSide.LEFT else 'R'} {tip.finger.value}"
                    cv2.putText(display, label, (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if compare_left > 0:
                compare_left -= 1
                plain = processor.process(cmp_plain.detect(image), (width, height))
                square_img, pad_x, pad_y = letterbox_square(image)
                side = square_img.shape[0]
                square_raw = cmp_square.detect(square_img)
                for det in square_raw:
                    # Map square-normalized coordinates back to the original frame.
                    lm = det.landmarks.astype(np.float64).copy()
                    lm[:, 0] = (lm[:, 0] * side - pad_x) / width
                    lm[:, 1] = (lm[:, 1] * side - pad_y) / height
                    sq_px = lm[:, :2] * [width, height]
                    match = next((h for h in plain if h.raw_label == det.label), None)
                    for x, y in sq_px:
                        cv2.circle(display, to_int_point(mirror_pixel((x, y), (width, height))), 4, (255, 255, 255), -1)
                    if match is not None:
                        plain_px = np.array([l.pixel for l in match.landmarks])
                        dist = np.linalg.norm(plain_px - sq_px, axis=1)
                        diffs.append(float(dist.mean()))
                        tip_diffs.extend(float(dist[i]) for i in (4, 8, 12, 16, 20))
                        compared_hands += 1

            panel = np.zeros((height, PANEL_WIDTH, 3), dtype=np.uint8)
            cv2.putText(panel, "Fingertips (original frame, px)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            for i, (fid, tip) in enumerate(tips.items()):
                color = COLORS[fid.side] if tip.valid else (110, 110, 110)
                text = f"{fid.name:<13} {tip.pixel[0]:7.1f} {tip.pixel[1]:6.1f}" if tip.valid else f"{fid.name:<13}   LOST"
                cv2.putText(panel, text, (10, 65 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            status = f"hands {len(hands)} | process {process_ms[-1]:.1f} ms"
            if compare_left:
                status += f" | COMPARING {COMPARE_FRAMES - compare_left}/{COMPARE_FRAMES}"
            cv2.putText(panel, status, (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow(window, np.hstack([display, panel]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")) and compare_left == 0:
                compare_left = COMPARE_FRAMES
            if key in (ord("s"), ord("S")):
                SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(SAMPLE_PATH), image)
                saved = True
                print(f"Saved {SAMPLE_PATH} ({len(hands)} hands visible)")
    finally:
        for d in (detector, cmp_plain, cmp_square):
            d.close()
        camera.close()
        cv2.destroyAllWindows()

    print("\n--- Fingertip report (copy this back) ---")
    print(f"frames: {frames}; hands per frame 0/1/2: {hands_hist[0]}/{hands_hist[1]}/{hands_hist[2]}")
    for fid in FingertipId:
        print(f"  {fid.name:<13} valid in {tip_valid[fid]}/{frames} frames")
    if process_ms:
        ordered = sorted(process_ms[5:] or process_ms)
        print(f"detect+landmarks+fingertips: median {ordered[len(ordered) // 2]:.1f} ms, "
              f"95th percentile {ordered[int(len(ordered) * 0.95) - 1]:.1f} ms")
    if compared_hands:
        d = np.array(diffs)
        t = np.array(tip_diffs)
        print(f"non-square comparison: {compared_hands} hand detections compared")
        print(f"  all landmarks  mean {d.mean():.1f} px, median {np.median(d):.1f} px, max {d.max():.1f} px")
        print(f"  fingertips     mean {t.mean():.1f} px, median {np.median(t):.1f} px, "
              f"95th percentile {np.percentile(t, 95):.1f} px")
    else:
        print("non-square comparison: not run")
    print(f"sample image saved: {saved}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
