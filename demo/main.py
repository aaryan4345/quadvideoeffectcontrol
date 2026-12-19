"""Start the hand tracking demo window.

From the project folder:
    .venv/bin/python demo/main.py
    .venv/bin/python demo/main.py --camera 1 --width 640 --height 480
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run as a script: make the project folder importable so "demo" resolves.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtWidgets import QApplication  # noqa: E402

from demo.interface import MainWindow  # noqa: E402
from hand_tracking import CameraConfig, DetectionConfig, EngineConfig, SelectionConfig  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand tracking & quadrilateral selection demo")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", type=str, default=None, help="path to hand_landmarker.task")
    parser.add_argument("--no-autostart", action="store_true", help="wait for Start instead of opening the camera")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = MainWindow(
        CameraConfig(index=args.camera, width=args.width, height=args.height),
        EngineConfig(detection=DetectionConfig(model_path=args.model),
                     selection=SelectionConfig(extract_region=True, perspective=True)),
        autostart=not args.no_autostart,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
