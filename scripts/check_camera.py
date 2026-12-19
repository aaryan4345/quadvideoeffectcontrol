"""Phase 3 camera check.

Lists which camera indices open, then shows a live preview from one camera
with the actual resolution and measured FPS. Press Q or Esc in the preview
window to quit; a short report is printed when it closes.

Run from the project folder in macOS Terminal (macOS will ask for camera access
the first time):
    .venv/bin/python scripts/check_camera.py            # camera 0
    .venv/bin/python scripts/check_camera.py --camera 1 # another camera
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2


def probe_cameras(max_index: int = 4) -> list[int]:
    """Return the indices that open and deliver a frame."""
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            found.append(index)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Camera access check")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    print("Probing camera indices 0-3 ...")
    available = probe_cameras()
    print(f"Cameras that delivered a frame: {available or 'none'}")
    if not available:
        print("No camera opened. If macOS showed a permission prompt, allow it and run again.\n"
              "Otherwise: System Settings > Privacy & Security > Camera > enable Terminal.")
        return 1

    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print(f"Camera {args.camera} did not open.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    frames = 0
    failed_reads = 0
    actual_size = None
    start = time.perf_counter()
    last = start
    fps = 0.0
    window = "Camera check - press Q or Esc to quit"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads > 30:
                    print("Camera stopped delivering frames.")
                    break
                continue
            frames += 1
            actual_size = (frame.shape[1], frame.shape[0])
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if frames > 1 else 0.0
            last = now

            display = cv2.flip(frame, 1)  # mirrored for display only
            text = f"camera {args.camera}  {actual_size[0]}x{actual_size[1]}  {fps:5.1f} FPS"
            cv2.putText(display, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow(window, display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    print("\n--- Camera report (copy this back) ---")
    print(f"available indices : {available}")
    print(f"camera used       : {args.camera}")
    print(f"requested size    : {args.width}x{args.height}")
    print(f"actual frame size : {actual_size[0]}x{actual_size[1]}" if actual_size else "actual frame size : none")
    print(f"frames captured   : {frames} in {elapsed:.1f} s")
    print(f"average FPS       : {frames / elapsed:.1f}" if elapsed > 0 else "average FPS       : n/a")
    print(f"failed reads      : {failed_reads}")
    return 0 if frames > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
