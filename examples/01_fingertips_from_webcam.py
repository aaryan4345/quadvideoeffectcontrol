"""Example 1 — the 10 fingertip coordinates from the webcam.

The smallest useful program: start the engine, read the camera, print where
each fingertip is. A window shows what is tracked (Q to quit).

Run from the project folder:
    .venv/bin/python examples/01_fingertips_from_webcam.py
    .venv/bin/python examples/01_fingertips_from_webcam.py --camera 1 --no-window
"""

from __future__ import annotations

import argparse

import cv2

from hand_tracking import (
    CameraConfig,
    CameraManager,
    EngineConfig,
    HandTrackingEngine,
    QuadrilateralConfig,
    RenderConfig,
    Renderer,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    parser.add_argument("--no-window", action="store_true", help="print only, no window")
    args = parser.parse_args()

    # Only fingertips are needed here, so the quadrilateral step is switched off.
    config = EngineConfig(quadrilateral=QuadrilateralConfig(enabled=False))
    renderer = Renderer(RenderConfig(mirror_display=True, fingertip_labels=True))

    with HandTrackingEngine(config) as engine, CameraManager(CameraConfig(index=args.camera)) as camera:
        for frame, result in engine.stream(camera):
            if result.frame_index % 15 == 0:  # print twice a second at 30 FPS
                parts = []
                for fingertip_id, tip in result.fingertips.items():
                    if tip.valid:  # LOST fingertips have no coordinates
                        x, y = tip.pixel
                        parts.append(f"{fingertip_id.name.lower()}=({x:.0f},{y:.0f})")
                print(f"frame {result.frame_index}: {result.status.message}; " + (" ".join(parts) or "no fingertips"))

            if not args.no_window:
                cv2.imshow("Example 1 - fingertips (Q to quit)", renderer.render(frame, result))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.max_frames is not None and result.frame_index + 1 >= args.max_frames:
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
