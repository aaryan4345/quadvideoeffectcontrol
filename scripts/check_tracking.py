"""Phase 8 live check: smoothing, hand loss and tracking states.

Pipeline: CameraManager -> MediaPipeHandDetector -> LandmarkProcessor ->
HandTracker -> evaluate_status. The window is mirrored (selfie view).

Drawn: smoothed hands in colour (LEFT orange, RIGHT blue; HELD hands grey),
raw (unsmoothed) fingertips as small white dots, and the tracking state.

Keys (click the window first):
  1 / 2 / 3   smoothing: none / EMA / One Euro
  [ / ]       One Euro min_cutoff down / up   (lower = smoother when still)
  - / =       One Euro beta down / up         (higher = less lag when moving)
  , / .       EMA alpha down / up             (lower = smoother, more lag)
  H           record 3 s holding BOTH hands STILL (measures jitter)
  M           record 3 s MOVING both hands fairly quickly (measures lag)
  Q / Esc     quit and print the report

Suggested test: for each of methods 1, 2, 3 press H (hands still), then M
(waving). Also quickly pull one hand out of view and back to see
TRACKING_LOST -> recovery.

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/check_tracking.py
"""

from __future__ import annotations

import dataclasses
import sys
from collections import Counter

import cv2
import numpy as np

from hand_tracking import (
    CameraConfig,
    CameraManager,
    DetectionConfig,
    FingertipId,
    HandSide,
    HandTracker,
    LandmarkProcessor,
    MediaPipeHandDetector,
    PointStatus,
    SmoothingConfig,
    evaluate_status,
    extract_fingertips,
)
from hand_tracking.core.coordinates import mirror_pixel, to_int_point

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
COLORS = {HandSide.LEFT: (0, 140, 255), HandSide.RIGHT: (255, 160, 0)}
QUAD = (FingertipId.LEFT_THUMB, FingertipId.LEFT_INDEX, FingertipId.RIGHT_THUMB, FingertipId.RIGHT_INDEX)
RECORD_FRAMES = 90
TIPS = (4, 8, 12, 16, 20)


def describe(cfg: SmoothingConfig) -> str:
    if cfg.method == "one_euro":
        return f"one_euro(min_cutoff={cfg.min_cutoff:.2f}, beta={cfg.beta:.2f})"
    if cfg.method == "ema":
        return f"ema(alpha={cfg.alpha:.2f})"
    return "none"


def analyse(kind: str, samples: list[dict]) -> str:
    """samples: per frame {side: (raw (5,2) px, smoothed (5,2) px)} for FRESH hands."""
    per_side_raw, per_side_smooth, lags = [], [], []
    for side in HandSide:
        seq = [s[side] for s in samples if side in s]
        if len(seq) < 10:
            continue
        raw = np.array([r for r, _ in seq])
        smooth = np.array([m for _, m in seq])
        # jitter = RMS frame-to-frame movement of the fingertips
        per_side_raw.append(np.sqrt((np.diff(raw, axis=0) ** 2).sum(axis=2).mean()))
        per_side_smooth.append(np.sqrt((np.diff(smooth, axis=0) ** 2).sum(axis=2).mean()))
        lags.append(np.linalg.norm(raw - smooth, axis=2).mean())
    if not per_side_raw:
        return "not enough frames with hands"
    if kind == "still":
        r, s = float(np.mean(per_side_raw)), float(np.mean(per_side_smooth))
        return f"jitter raw {r:.2f} px/frame -> smoothed {s:.2f} px/frame ({(1 - s / r) * 100 if r else 0:.0f}% less)"
    return f"lag (smoothed vs raw) mean {float(np.mean(lags)):.1f} px; raw motion {float(np.mean(per_side_raw)):.1f} px/frame"


def main() -> int:
    config = SmoothingConfig()
    camera = CameraManager(CameraConfig(index=0, width=1280, height=720))
    detector = MediaPipeHandDetector(DetectionConfig(num_hands=2))
    processor = LandmarkProcessor()
    tracker = HandTracker(config)
    camera.open()
    detector.open()

    recording: tuple[str, list] | None = None
    results: list[str] = []
    states: Counter = Counter()
    transitions: list[str] = []
    last_state = None
    held_frames = 0
    window = "Tracking check - 1/2/3 method, [ ] - = , . tune, H still, M move, Q quit"
    try:
        while True:
            frame = camera.read()
            height, width = frame.image.shape[:2]
            raw = detector.detect(frame.image, frame.timestamp_ms)
            out = tracker.update(processor.process(raw, (width, height)), frame.timestamp_ms, (width, height))
            tips = extract_fingertips(out.left, out.right)
            status = evaluate_status(initialized=True, left=out.left, right=out.right, fingertips=tips,
                                     selected=QUAD, recently_lost=out.recently_lost)
            states[status.state.name] += 1
            if status.state != last_state:
                transitions.append(status.state.name)
                last_state = status.state
            held_frames += sum(1 for h in (out.left, out.right) if h is not None and h.status is PointStatus.HELD)

            display = cv2.flip(frame.image, 1)
            sample = {}
            for side in HandSide:
                hand, raw_hand = out.hand(side), (out.raw_left if side is HandSide.LEFT else out.raw_right)
                if hand is None:
                    continue
                color = COLORS[side] if hand.status is PointStatus.FRESH else (150, 150, 150)
                pts = [to_int_point(mirror_pixel(lm.pixel, (width, height))) for lm in hand.landmarks]
                for a, b in CONNECTIONS:
                    cv2.line(display, pts[a], pts[b], color, 2)
                for i in TIPS:
                    cv2.circle(display, pts[i], 7, color, 2)
                if raw_hand is not None:
                    for i in TIPS:
                        cv2.circle(display, to_int_point(mirror_pixel(raw_hand.landmarks[i].pixel, (width, height))), 3,
                                   (255, 255, 255), -1)
                    if hand.status is PointStatus.FRESH:
                        sample[side] = (np.array([raw_hand.landmarks[i].pixel for i in TIPS]),
                                        np.array([hand.landmarks[i].pixel for i in TIPS]))

            if recording is not None:
                kind, frames = recording
                frames.append(sample)
                if len(frames) >= RECORD_FRAMES:
                    line = f"[{kind}] {describe(config)}: {analyse(kind, frames)}"
                    results.append(line)
                    print(line)
                    recording = None

            cv2.rectangle(display, (0, 0), (width, 80), (0, 0, 0), -1)
            cv2.putText(display, f"{status.state.name}  |  {status.message}", (15, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            rec = f"  |  RECORDING {recording[0]} {len(recording[1])}/{RECORD_FRAMES}" if recording else ""
            cv2.putText(display, f"smoothing: {describe(config)}{rec}", (15, 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            new = config
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                new = dataclasses.replace(config, method="none")
            elif key == ord("2"):
                new = dataclasses.replace(config, method="ema")
            elif key == ord("3"):
                new = dataclasses.replace(config, method="one_euro")
            elif key == ord("["):
                new = dataclasses.replace(config, min_cutoff=max(0.05, config.min_cutoff * 0.8))
            elif key == ord("]"):
                new = dataclasses.replace(config, min_cutoff=config.min_cutoff * 1.25)
            elif key == ord("-"):
                new = dataclasses.replace(config, beta=max(0.0, config.beta * 0.8 if config.beta > 0.1 else 0.0))
            elif key == ord("="):
                new = dataclasses.replace(config, beta=config.beta * 1.25 if config.beta > 0 else 0.5)
            elif key == ord(","):
                new = dataclasses.replace(config, alpha=max(0.05, round(config.alpha - 0.05, 2)))
            elif key == ord("."):
                new = dataclasses.replace(config, alpha=min(1.0, round(config.alpha + 0.05, 2)))
            elif key in (ord("h"), ord("H")) and recording is None:
                recording = ("still", [])
            elif key in (ord("m"), ord("M")) and recording is None:
                recording = ("move", [])
            if new is not config:
                config = new
                tracker.update_config(config)
    finally:
        detector.close()
        camera.close()
        cv2.destroyAllWindows()

    print("\n--- Tracking report (copy this back) ---")
    print("\n".join(results) if results else "no recordings made")
    print(f"final smoothing: {describe(config)}")
    print(f"frames per state: {dict(states)}")
    print(f"HELD hand-frames: {held_frames}")
    short = transitions[-40:]
    print(f"last state transitions: {' -> '.join(short)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
