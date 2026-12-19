"""Phase 11 live check: the whole pipeline through HandTrackingEngine.

Uses only the public API: HandTrackingEngine + CameraManager + engine.stream().
Mirrored (selfie) display. Drawing here is deliberately minimal; the proper
renderer and GUI come in Phase 12.

Keys (click the window first):
  1-4  fingertip presets (thumbs+index, thumbs+middle, index+middle, thumbs+pinky)
       — changed live with engine.update_config (no model reload)
  S    toggle all selection outputs (mask, cut-out, perspective) live
  R    engine.reset()
  Q / Esc  quit and print the report

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/check_engine.py
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

from hand_tracking import (
    CameraConfig,
    CameraManager,
    EngineConfig,
    FingertipId as F,
    HandSide,
    HandTrackingEngine,
    QuadrilateralConfig,
    SelectionConfig,
)
from hand_tracking.core.coordinates import mirror_pixel, to_int_point

PRESETS = {
    ord("1"): (F.LEFT_THUMB, F.LEFT_INDEX, F.RIGHT_THUMB, F.RIGHT_INDEX),
    ord("2"): (F.LEFT_THUMB, F.LEFT_MIDDLE, F.RIGHT_THUMB, F.RIGHT_MIDDLE),
    ord("3"): (F.LEFT_INDEX, F.LEFT_MIDDLE, F.RIGHT_INDEX, F.RIGHT_MIDDLE),
    ord("4"): (F.LEFT_THUMB, F.LEFT_PINKY, F.RIGHT_THUMB, F.RIGHT_PINKY),
}
COLORS = {HandSide.LEFT: (0, 140, 255), HandSide.RIGHT: (255, 160, 0)}
STAGES = ["capture_ms", "detection_ms", "landmark_ms", "smoothing_ms", "fingertip_ms", "quadrilateral_ms",
          "mask_ms", "extraction_ms", "perspective_ms", "total_ms"]


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


def main() -> int:
    selection_on = SelectionConfig(mask=True, extract_region=True, perspective=True)
    config = EngineConfig()
    stage_ms: dict[str, list[float]] = defaultdict(list)
    states: Counter = Counter()
    fps_values: list[float] = []
    live_changes = Counter()
    window = "Engine check - 1-4 fingertips, S selection, R reset, Q quit"

    with HandTrackingEngine(config) as engine, CameraManager(CameraConfig(index=0, width=1280, height=720)) as camera:
        for image, result in engine.stream(camera):
            states[result.status.state.name] += 1
            for stage in STAGES:
                value = getattr(result.timings, stage)
                if value is not None:
                    stage_ms[stage].append(value)
            if result.timings.fps:
                fps_values.append(result.timings.fps)

            w, h = result.frame_size
            display = cv2.flip(image, 1)
            for hand in result.hands:
                for lm in hand.landmarks:
                    cv2.circle(display, to_int_point(mirror_pixel(lm.pixel, (w, h))), 3, COLORS[hand.side], -1)
            for fid in engine.config.quadrilateral.fingertips:
                tip = result.fingertip(fid)
                if tip.valid:
                    cv2.circle(display, to_int_point(mirror_pixel(tip.pixel, (w, h))), 9, COLORS[fid.side], 2)
            quad = result.quadrilateral
            if quad is not None and quad.vertices is not None:
                poly = np.array([to_int_point(mirror_pixel(tuple(v), (w, h))) for v in quad.vertices], np.int32)
                cv2.polylines(display, [poly], True, (0, 255, 0) if quad.valid else (0, 0, 255), 3)
            if result.selection is not None and result.selection.warped is not None:
                thumb = result.selection.warped
                scale = 240 / max(thumb.shape[:2])
                thumb = cv2.resize(thumb, (max(1, int(thumb.shape[1] * scale)), max(1, int(thumb.shape[0] * scale))))
                th, tw = thumb.shape[:2]
                display[h - th - 10:h - 10, w - tw - 10:w - 10] = thumb

            t = result.timings
            cv2.rectangle(display, (0, 0), (w, 80), (0, 0, 0), -1)
            cv2.putText(display, f"{result.status.state.name}: {result.status.message}", (15, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            sel = "ON" if engine.config.selection.any_enabled else "off"
            cv2.putText(display, f"fps {t.fps or 0:.1f} | total {t.total_ms:.1f} ms | detect {t.detection_ms:.1f} ms"
                                 f" | selection {sel} | frame {result.frame_index}", (15, 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in PRESETS:
                engine.update_config(quadrilateral=QuadrilateralConfig(fingertips=PRESETS[key]))
                live_changes[f"preset {chr(key)}"] += 1
            elif key in (ord("s"), ord("S")):
                engine.update_config(selection=SelectionConfig() if engine.config.selection.any_enabled
                                     else selection_on)
                live_changes["selection toggle"] += 1
            elif key in (ord("r"), ord("R")):
                engine.reset()
                live_changes["reset"] += 1
    cv2.destroyAllWindows()

    frames = sum(states.values())
    print("\n--- Engine report (copy this back) ---")
    print(f"frames: {frames}; states: {dict(states)}")
    print("stage times, ms (median / 95th percentile / frames where the stage ran):")
    for stage in STAGES:
        values = stage_ms.get(stage)
        if values:
            print(f"  {stage:<17} {statistics.median(values):7.2f} / {pct(values, 0.95):7.2f} / {len(values)}")
    if fps_values:
        print(f"processing fps (engine, rolling): median {statistics.median(fps_values):.1f}")
    print(f"live changes used: {dict(live_changes) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
