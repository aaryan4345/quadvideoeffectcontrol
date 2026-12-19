"""Phase 5 real-camera check for hand_tracking.CameraManager.

Steps:
  1. Lists cameras with list_cameras().
  2. Opens the chosen camera through CameraManager and shows a mirrored preview
     with the actual resolution and measured FPS.
  3. Press Q or Esc to finish. While it runs you may also test disconnection
     handling by closing the laptop lid briefly or (for a USB camera) unplugging it.
  4. Prints a report to copy back.

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/check_camera_manager.py
    .venv/bin/python scripts/check_camera_manager.py --camera 1 --width 640 --height 480
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from hand_tracking import CameraConfig, CameraDisconnectedError, CameraManager, CameraOpenError, list_cameras


def main() -> int:
    parser = argparse.ArgumentParser(description="CameraManager check")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    print("Listing cameras (indices 0-3) ...")
    cameras = list_cameras()
    for info in cameras:
        print(f"  index {info.index}: {info.width}x{info.height}")
    if not cameras:
        print("  none found")

    config = CameraConfig(index=args.camera, width=args.width, height=args.height)
    camera = CameraManager(config)
    try:
        camera.open()
    except CameraOpenError as error:
        print(f"OPEN FAILED: {error}")
        return 1

    frames = 0
    capture_ms_total = 0.0
    disconnects = 0
    reconnects = 0
    start = time.perf_counter()
    window = "CameraManager check - press Q or Esc to quit"
    try:
        while True:
            try:
                frame = camera.read()
            except CameraDisconnectedError as error:
                disconnects += 1
                print(f"DISCONNECTED: {error}\nTrying to reconnect ...")
                try:
                    camera.reconnect(attempts=5, delay_s=1.0)
                    reconnects += 1
                    print("Reconnected.")
                    continue
                except CameraOpenError as reopen_error:
                    print(f"RECONNECT FAILED: {reopen_error}")
                    break
            frames += 1
            capture_ms_total += frame.capture_ms
            display = cv2.flip(frame.image, 1)  # mirror for display only
            fps = camera.measured_fps
            text = f"{frame.size[0]}x{frame.size[1]}  {fps:5.1f} FPS" if fps else f"{frame.size[0]}x{frame.size[1]}"
            cv2.putText(display, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow(window, display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        last_resolution = camera.actual_resolution
        last_fps = camera.measured_fps
        camera.close()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    print("\n--- CameraManager report (copy this back) ---")
    print(f"cameras listed      : {[(c.index, c.width, c.height) for c in cameras]}")
    print(f"camera used         : {args.camera}")
    print(f"requested size      : {args.width}x{args.height}")
    print(f"actual size         : {last_resolution[0]}x{last_resolution[1]}" if last_resolution else "actual size         : n/a")
    print(f"frames              : {frames} in {elapsed:.1f} s ({frames / elapsed:.1f} FPS overall)")
    print(f"measured FPS (last) : {last_fps:.1f}" if last_fps else "measured FPS (last) : n/a")
    print(f"avg read() time     : {capture_ms_total / frames:.1f} ms" if frames else "avg read() time     : n/a")
    print(f"disconnects         : {disconnects}, reconnects: {reconnects}")
    print(f"camera released     : {not camera.is_open}")
    return 0 if frames else 1


if __name__ == "__main__":
    sys.exit(main())
