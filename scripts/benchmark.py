"""Phase 13 benchmark: engine speed per stage, by resolution and detector setting.

Two sources:
  --source synthetic  (default) random-noise frames, no hands, no camera. MediaPipe's
                      palm detector runs on every frame (no hand to track), so this is the
                      no-hands case, not the with-hands case.
  --source camera     the real webcam. Keep BOTH hands in view, making the "frame"
                      gesture; only frames where both hands are tracked are measured.
                      A small preview window shows whether both hands are seen (drawing
                      happens outside the timed engine call; --no-preview hides it).

Each setting is measured in several alternating rounds to reduce order effects.
Selection outputs (mask, cut-out, perspective) are on, so their cost is included
whenever the quadrilateral is valid.

Examples (from the project folder):
    .venv/bin/python scripts/benchmark.py
    .venv/bin/python scripts/benchmark.py --source camera --resolutions 1280x720 640x480
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import defaultdict

import numpy as np

from hand_tracking import (
    CameraConfig,
    CameraManager,
    DetectionConfig,
    EngineConfig,
    HandTrackingEngine,
    SelectionConfig,
)

SETTINGS = {
    "mediapipe-default": DetectionConfig(cpu_num_threads=None),  # MediaPipe decides
    "package-default": DetectionConfig(),                         # 4 threads (Phase 13 decision)
    "cpu-2": DetectionConfig(cpu_num_threads=2),
    "cpu-4": DetectionConfig(cpu_num_threads=4),
    "cpu-6": DetectionConfig(cpu_num_threads=6),
    "gpu": DetectionConfig(delegate="gpu"),
}
STAGES = ["detection_ms", "landmark_ms", "smoothing_ms", "fingertip_ms", "quadrilateral_ms",
          "mask_ms", "extraction_ms", "perspective_ms", "total_ms"]


def p95(values):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]


def run_synthetic(engine, size, frames, rng):
    w, h = size
    images = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(4)]
    for i in range(15):  # warm-up
        engine.process_frame(images[i % 4], i * 33)
    out = []
    for i in range(frames):
        out.append(engine.process_frame(images[i % 4], 10_000 + i * 33).timings)
    return out, frames


def show_preview(image, result, label, measured, frames):
    """Small mirrored preview so the user can keep both hands in view (outside the timed code)."""
    import cv2

    from hand_tracking import Renderer, RenderConfig

    renderer = show_preview.__dict__.setdefault(
        "renderer", Renderer(RenderConfig(mirror_display=True, performance=False, quadrilateral_fill=False)))
    picture = renderer.render(image, result)
    both = result.left_hand is not None and result.right_hand is not None
    text = f"{label}: {measured}/{frames} frames  |  " + ("BOTH hands - measuring" if both else "show BOTH hands")
    cv2.rectangle(picture, (0, picture.shape[0] - 40), (picture.shape[1], picture.shape[0]), (0, 0, 0), -1)
    cv2.putText(picture, text, (10, picture.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0) if both else (0, 0, 255), 2)
    scale = 640 / picture.shape[1]
    cv2.imshow("Benchmark preview (timings exclude this window)",
               cv2.resize(picture, (640, int(picture.shape[0] * scale))))
    cv2.waitKey(1)


def run_camera(engine, camera, frames, timeout_s=30.0, label="", preview=True):
    out, seen = [], 0
    end = time.monotonic() + timeout_s
    warm = 0
    while len(out) < frames and time.monotonic() < end:
        captured = camera.read()
        result = engine.process_frame(captured.image, captured.timestamp_ms)
        seen += 1
        if preview:
            show_preview(captured.image, result, label, len(out), frames)
        if warm < 15:
            warm += 1
            continue
        if result.left_hand is not None and result.right_hand is not None:
            out.append(result.timings)
    return out, seen


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic", "camera"], default="synthetic")
    parser.add_argument("--resolutions", nargs="+", default=["640x480", "960x540", "1280x720", "1920x1080"])
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument("--frames", type=int, default=60, help="measured frames per round")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--no-preview", action="store_true", help="camera source: do not show the preview window")
    args = parser.parse_args(argv)
    sizes = [tuple(int(v) for v in r.lower().split("x")) for r in args.resolutions]
    selection = SelectionConfig(mask=True, extract_region=True, perspective=True)
    rng = np.random.default_rng(0)

    data: dict[tuple, list] = defaultdict(list)
    seen_total: dict[tuple, int] = defaultdict(int)
    actual_size: dict[tuple, tuple] = {}
    for size in sizes:
        camera = None
        if args.source == "camera":
            camera = CameraManager(CameraConfig(width=size[0], height=size[1]))
            camera.open()
            print(f"\nCamera at {camera.actual_resolution} — keep BOTH hands in view (frame gesture)...")
        try:
            for rnd in range(args.rounds):
                order = args.settings if rnd % 2 == 0 else list(reversed(args.settings))
                for name in order:
                    config = EngineConfig(detection=SETTINGS[name], selection=selection)
                    with HandTrackingEngine(config) as engine:
                        if camera is None:
                            timings, seen = run_synthetic(engine, size, args.frames, rng)
                            actual_size[(size, name)] = size
                        else:
                            timings, seen = run_camera(engine, camera, args.frames,
                                                       label=f"{size[0]}x{size[1]} {name}",
                                                       preview=not args.no_preview)
                            actual_size[(size, name)] = camera.actual_resolution
                    data[(size, name)].extend(timings)
                    seen_total[(size, name)] += seen
                    print(f"  {size[0]}x{size[1]} {name:<17} round {rnd + 1}: {len(timings)} frames measured",
                          flush=True)
        finally:
            if camera is not None:
                camera.close()

    print("\n--- Benchmark report (copy this back) ---")
    print(f"source: {args.source}; frames per round: {args.frames}; rounds: {args.rounds}; "
          "selection outputs on")
    print("median ms (95th percentile in brackets)")
    header = f"{'resolution':<11} {'setting':<17} {'n':>4}  {'detection':>16} {'other stages':>13} " \
             f"{'selection':>16} {'total':>16} {'max fps':>8}"
    print(header)
    for size in sizes:
        for name in args.settings:
            timings = data[(size, name)]
            res = actual_size.get((size, name), size)
            label = f"{res[0]}x{res[1]}"
            if not timings:
                print(f"{label:<11} {name:<17} {0:>4}  no frames with both hands")
                continue
            det = [t.detection_ms for t in timings]
            other = [t.landmark_ms + t.smoothing_ms + t.fingertip_ms + (t.quadrilateral_ms or 0) for t in timings]
            sel = [(t.mask_ms or 0) + (t.extraction_ms or 0) + (t.perspective_ms or 0) for t in timings]
            tot = [t.total_ms for t in timings]
            print(f"{label:<11} {name:<17} {len(timings):>4}  "
                  f"{statistics.median(det):7.2f} ({p95(det):6.2f}) {statistics.median(other):13.2f} "
                  f"{statistics.median(sel):7.2f} ({p95(sel):6.2f}) "
                  f"{statistics.median(tot):7.2f} ({p95(tot):6.2f}) {1000 / statistics.median(tot):8.0f}")
        if args.source == "camera":
            for name in args.settings:
                n, seen = len(data[(size, name)]), seen_total[(size, name)]
                if seen:
                    print(f"    {name}: both hands in {n}/{seen} frames")
    print("'max fps' = 1000 / median total: what the engine could do if the camera were faster.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
