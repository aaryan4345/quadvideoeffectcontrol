"""Example 2 — frames from another source: a video file, written to a CSV.

The engine does not need the webcam. Any BGR uint8 image works, so frames can
come from a video file, a screen capture or another library. Timestamps are
taken from the video's own clock so smoothing behaves the same at any speed.

Output: one CSV row per frame with the state and all 10 fingertips (pixels;
empty when a fingertip is not tracked). Optionally an annotated copy of the video.

Run from the project folder:
    .venv/bin/python examples/02_process_video_file.py my_video.mp4
    .venv/bin/python examples/02_process_video_file.py my_video.mp4 --csv out.csv --annotated out.mp4
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from hand_tracking import EngineConfig, FingertipId, HandTrackingEngine, Renderer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--csv", type=Path, default=None, help="default: <video name>_fingertips.csv")
    parser.add_argument("--annotated", type=Path, default=None, help="also write a video with drawings")
    args = parser.parse_args(argv)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"Could not open {args.video}")
        return 1
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    csv_path = args.csv or args.video.with_name(args.video.stem + "_fingertips.csv")
    renderer = Renderer() if args.annotated else None
    writer = None

    columns = ["frame", "time_ms", "state"]
    for fid in FingertipId:
        columns += [f"{fid.name.lower()}_x", f"{fid.name.lower()}_y"]

    frames = 0
    with HandTrackingEngine(EngineConfig()) as engine, csv_path.open("w", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(columns)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            time_ms = int(round(frames * 1000.0 / fps))  # the video's clock, not the wall clock
            result = engine.process_frame(frame, time_ms)
            row = [result.frame_index, time_ms, result.status.state.name]
            for fid in FingertipId:
                tip = result.fingertip(fid)
                row += [f"{tip.pixel[0]:.1f}", f"{tip.pixel[1]:.1f}"] if tip.valid else ["", ""]
            table.writerow(row)

            if renderer is not None:
                picture = renderer.render(frame, result)
                if writer is None:
                    h, w = picture.shape[:2]
                    writer = cv2.VideoWriter(str(args.annotated), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(picture)
            frames += 1
    capture.release()
    if writer is not None:
        writer.release()
    print(f"Processed {frames} frames -> {csv_path}" + (f" and {args.annotated}" if args.annotated else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
