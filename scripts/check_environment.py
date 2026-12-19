"""Phase 3 environment check (no camera needed).

Verifies that the approved packages import, that the OpenCV and MediaPipe
functions this project plans to use exist, and that the hand model loads and
runs on a synthetic image.

Run from the project folder:
    .venv/bin/python scripts/check_environment.py
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
    if not ok:
        failures.append(label)


def info(label: str, value: object) -> None:
    print(f"  [INFO] {label}: {value}")


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.platform()} ({platform.machine()})")

    print("\n1. Package imports")
    import numpy as np
    import cv2
    import mediapipe as mp
    import PySide6
    import pytest

    check("numpy", True, np.__version__)
    check("opencv", True, cv2.__version__)
    check("mediapipe", True, getattr(mp, "__version__", "version attribute missing"))
    check("PySide6", True, PySide6.__version__)
    check("pytest", True, pytest.__version__)

    print("\n2. OpenCV functions planned for camera, geometry and selection")
    for name in [
        "VideoCapture", "cvtColor", "flip", "fillPoly", "fillConvexPoly",
        "getPerspectiveTransform", "warpPerspective", "boundingRect",
        "contourArea", "convexHull", "polylines", "circle", "putText",
        "addWeighted", "bitwise_and",
    ]:
        check(f"cv2.{name}", hasattr(cv2, name))

    print("\n3. MediaPipe Tasks hand landmarker API")
    vision = mp.tasks.vision
    for obj, name in [
        (mp.tasks, "BaseOptions"),
        (vision, "HandLandmarker"),
        (vision, "HandLandmarkerOptions"),
        (vision, "RunningMode"),
        (mp, "Image"),
        (mp, "ImageFormat"),
    ]:
        check(f"{getattr(obj, '__name__', 'mp')}.{name}", hasattr(obj, name))
    check("RunningMode has IMAGE/VIDEO/LIVE_STREAM",
          all(hasattr(vision.RunningMode, m) for m in ("IMAGE", "VIDEO", "LIVE_STREAM")))
    info("BaseOptions.Delegate available", hasattr(mp.tasks.BaseOptions, "Delegate"))
    info("legacy mp.solutions available (not used)", hasattr(mp, "solutions"))

    print("\n4. Model load and inference on synthetic images")
    check("model file exists", MODEL_PATH.is_file(), str(MODEL_PATH))
    if MODEL_PATH.is_file():
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            check("HandLandmarker created (VIDEO mode, num_hands=2)", True)
            blank_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timings = []
            result = None
            for i in range(20):
                start = time.perf_counter()
                result = landmarker.detect_for_video(image, i * 33)
                timings.append((time.perf_counter() - start) * 1000)
            check("detect_for_video runs", result is not None)
            fields = [f for f in ("hand_landmarks", "hand_world_landmarks", "handedness") if hasattr(result, f)]
            check("result has hand_landmarks, hand_world_landmarks, handedness", len(fields) == 3, str(fields))
            check("blank image gives 0 hands", len(result.hand_landmarks) == 0,
                  f"{len(result.hand_landmarks)} hands")
            timings.sort()
            print(f"  [INFO] blank 1280x720 frame, 20 runs: median {timings[10]:.1f} ms, "
                  f"min {timings[0]:.1f} ms, max {timings[-1]:.1f} ms "
                  "(palm detection only, no hand present — not a real benchmark)")

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
