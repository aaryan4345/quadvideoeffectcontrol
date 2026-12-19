"""Phase 6 live check: two-hand detection and left/right labels.

The detector receives the UN-mirrored camera frame (as the engine will). The
window shows a mirrored, selfie-style view so it feels natural. Each hand is
drawn with the raw MediaPipe label it received.

Guided steps (press SPACE to record each one for ~3 seconds, N to skip):
  1. Show only your LEFT hand
  2. Show only your RIGHT hand
  3. Show BOTH hands, uncrossed
  4. Show BOTH hands with wrists CROSSED (left hand on the right side)
  5. Show BOTH hands, backs of hands toward the camera
Other keys: S saves the current (un-mirrored) frame to tests/data/hands_sample.jpg
for an automated test (stays on your computer; not committed unless you agree).
Q or Esc quits early. A report to copy back is printed at the end.

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/check_handedness.py
"""

from __future__ import annotations

import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from hand_tracking import CameraConfig, CameraManager, DetectionConfig, MediaPipeHandDetector

STEPS = [
    ("left_only", "Show only your LEFT hand", 1),
    ("right_only", "Show only your RIGHT hand", 1),
    ("both", "Show BOTH hands, not crossed", 2),
    ("both_crossed", "Show BOTH hands with wrists CROSSED", 2),
    ("both_backs", "Show BOTH hands, BACKS toward the camera", 2),
]
FRAMES_PER_STEP = 90
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "tests" / "data" / "hands_sample.jpg"
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
COLORS = {"Left": (255, 140, 0), "Right": (0, 200, 255), "Unknown": (160, 160, 160)}  # BGR


def draw_hand(display: np.ndarray, hand, width: int, height: int) -> None:
    # Detection ran on the un-mirrored frame; the display is mirrored, so x -> width - x.
    pts = [(int(width - x * width), int(y * height)) for x, y, _ in hand.landmarks]
    color = COLORS.get(hand.label, COLORS["Unknown"])
    for a, b in CONNECTIONS:
        cv2.line(display, pts[a], pts[b], color, 2)
    for i, p in enumerate(pts):
        cv2.circle(display, p, 6 if i in (4, 8, 12, 16, 20) else 3, color, -1)
    wx, wy = pts[0]
    cv2.putText(display, f"MediaPipe: {hand.label} {hand.score:.2f}", (wx - 90, wy + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def summarise(step: str, expected_hands: int, records: list[list]) -> list[str]:
    counts = Counter(len(r) for r in records)
    lines = [f"[{step}] frames={len(records)}  hands per frame: 0={counts[0]} 1={counts[1]} 2={counts[2]}"]
    labels = Counter(h.label for r in records for h in r)
    scores = [h.score for r in records for h in r]
    lines.append(f"    labels: {dict(labels)}  mean score: {statistics.mean(scores):.2f}" if scores else "    labels: none")
    if step == "left_only":
        ok = sum(1 for r in records if len(r) == 1 and r[0].label == "Left")
        lines.append(f"    one hand labelled Left: {ok}/{len(records)}")
    elif step == "right_only":
        ok = sum(1 for r in records if len(r) == 1 and r[0].label == "Right")
        lines.append(f"    one hand labelled Right: {ok}/{len(records)}")
    else:
        two = [r for r in records if len(r) == 2]
        distinct = sum(1 for r in two if {h.label for h in r} == {"Left", "Right"})
        lines.append(f"    two hands with one Left + one Right: {distinct}/{len(two)}")
        # In the UN-mirrored image the user's left hand appears on the image's RIGHT side
        # (x > the other hand's x) when hands are not crossed.
        left_on_image_right = sum(
            1 for r in two if {h.label for h in r} == {"Left", "Right"}
            and next(h for h in r if h.label == "Left").landmarks[0, 0]
            > next(h for h in r if h.label == "Right").landmarks[0, 0]
        )
        lines.append(f"    'Left' wrist further right in un-mirrored image: {left_on_image_right}/{distinct}")
    return lines


def main() -> int:
    camera = CameraManager(CameraConfig(index=0, width=1280, height=720))
    detector = MediaPipeHandDetector(DetectionConfig(num_hands=2))
    camera.open()
    detector.open()

    step_index = 0
    recording: list[list] | None = None
    results: dict[str, list[list]] = {}
    detect_ms: list[float] = []
    visibility_seen = presence_seen = False
    saved_sample = False
    window = "Handedness check - SPACE record, N skip, S save sample, Q quit"
    try:
        while step_index < len(STEPS):
            frame = camera.read()
            t0 = time.perf_counter()
            hands = detector.detect(frame.image, frame.timestamp_ms)
            detect_ms.append((time.perf_counter() - t0) * 1000)
            visibility_seen |= any(h.visibility is not None for h in hands)
            presence_seen |= any(h.presence is not None for h in hands)

            height, width = frame.image.shape[:2]
            display = cv2.flip(frame.image, 1)
            for hand in hands:
                draw_hand(display, hand, width, height)

            key_name, instruction, _ = STEPS[step_index]
            if recording is not None:
                recording.append(hands)
                status = f"RECORDING {len(recording)}/{FRAMES_PER_STEP}"
                if len(recording) >= FRAMES_PER_STEP:
                    results[key_name] = recording
                    recording = None
                    step_index += 1
            else:
                status = "press SPACE to record, N to skip"
            cv2.rectangle(display, (0, 0), (width, 90), (0, 0, 0), -1)
            cv2.putText(display, f"Step {min(step_index + 1, len(STEPS))}/{len(STEPS)}: {instruction}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(display, f"{status}   hands: {len(hands)}   detect: {detect_ms[-1]:.1f} ms", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" ") and recording is None:
                recording = []
            elif key in (ord("n"), ord("N")) and recording is None:
                step_index += 1
            elif key in (ord("s"), ord("S")):
                SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(SAMPLE_PATH), frame.image)  # un-mirrored original
                saved_sample = True
                print(f"Saved {SAMPLE_PATH} ({len(hands)} hands visible)")
    finally:
        detector.close()
        camera.close()
        cv2.destroyAllWindows()

    print("\n--- Handedness report (copy this back) ---")
    for key_name, _, expected in STEPS:
        if key_name in results:
            print("\n".join(summarise(key_name, expected, results[key_name])))
        else:
            print(f"[{key_name}] skipped")
    if detect_ms:
        ordered = sorted(detect_ms[5:] or detect_ms)  # ignore the first few warm-up frames
        print(f"detection time: median {ordered[len(ordered) // 2]:.1f} ms, "
              f"95th percentile {ordered[int(len(ordered) * 0.95) - 1]:.1f} ms over {len(ordered)} frames")
    print(f"landmark visibility values provided: {visibility_seen}; presence values provided: {presence_seen}")
    print(f"sample image saved: {saved_sample}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
