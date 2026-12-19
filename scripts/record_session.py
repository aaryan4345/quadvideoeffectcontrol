"""Record raw hand-detection data for offline smoothing analysis.

Saves ONLY numbers (timestamps, labels, scores and the 21 normalized landmark
coordinates per hand) — no images. The file stays on this computer in
data/sessions/ (excluded from git).

Guided segments (press SPACE to start each, N to skip):
  1. still  — hold BOTH hands as still as you comfortably can (resting your
              elbows on the desk helps)
  2. slow   — move both hands slowly, like tracing a shape
  3. fast   — wave both hands quickly
  4. dropout — repeatedly pull one hand out of view and back
Each segment records 6 seconds. Q or Esc quits (data so far is saved).

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/record_session.py
Then analyse with:
    .venv/bin/python scripts/analyze_smoothing.py data/sessions/<file>.json.gz
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import cv2

from hand_tracking import CameraConfig, CameraManager, DetectionConfig, MediaPipeHandDetector

SEGMENTS = [
    ("still", "Hold BOTH hands STILL"),
    ("slow", "Move BOTH hands SLOWLY"),
    ("fast", "Wave BOTH hands QUICKLY"),
    ("dropout", "Pull ONE hand out of view and back, repeatedly"),
]
SEGMENT_SECONDS = 6.0
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "sessions"


def main() -> int:
    camera = CameraManager(CameraConfig(index=0, width=1280, height=720))
    detector = MediaPipeHandDetector(DetectionConfig(num_hands=2))
    camera.open()
    detector.open()
    session = {"frame_size": None, "segments": {}}
    index = 0
    recording_since: float | None = None
    frames: list = []
    window = "Session recorder - SPACE start segment, N skip, Q quit"
    try:
        while index < len(SEGMENTS):
            frame = camera.read()
            height, width = frame.image.shape[:2]
            session["frame_size"] = [width, height]
            hands = detector.detect(frame.image, frame.timestamp_ms)
            name, instruction = SEGMENTS[index]

            if recording_since is not None:
                frames.append({
                    "t": frame.timestamp_ms,
                    "hands": [{"label": h.label, "score": round(h.score, 4),
                               "lm": [[round(float(v), 6) for v in row] for row in h.landmarks]} for h in hands],
                })
                elapsed = time.monotonic() - recording_since
                status = f"RECORDING {name}: {SEGMENT_SECONDS - elapsed:.1f} s left"
                if elapsed >= SEGMENT_SECONDS:
                    session["segments"][name] = frames
                    frames, recording_since = [], None
                    index += 1
            else:
                status = "press SPACE to start, N to skip"

            display = cv2.flip(frame.image, 1)
            for h in hands:
                for x, y, _ in h.landmarks:
                    cv2.circle(display, (int(width - x * width), int(y * height)), 3, (0, 255, 0), -1)
            cv2.rectangle(display, (0, 0), (width, 80), (0, 0, 0), -1)
            cv2.putText(display, f"{index + 1 if index < len(SEGMENTS) else len(SEGMENTS)}/{len(SEGMENTS)}: "
                        f"{instruction}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(display, f"{status}   hands: {len(hands)}", (15, 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" ") and recording_since is None:
                recording_since, frames = time.monotonic(), []
            elif key in (ord("n"), ord("N")) and recording_since is None:
                index += 1
    finally:
        detector.close()
        camera.close()
        cv2.destroyAllWindows()

    if not session["segments"]:
        print("Nothing recorded.")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"session_{time.strftime('%Y%m%d_%H%M%S')}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(session, handle)
    counts = {k: len(v) for k, v in session["segments"].items()}
    print(f"\nSaved {path}\nframes per segment: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
