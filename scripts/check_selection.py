"""Phase 10 live check: selection mask, transparent cut-out and perspective warp.

Main window: mirrored (selfie) camera view. The green outline is the
quadrilateral; the blue tint is the MASK drawn on top of the view and the
yellow box is the cut-out's BOUNDING RECTANGLE, so you can see directly whether
the selection lines up with the outline.

Extra windows (when the quadrilateral is valid), each with its size underneath:
  "Mask"         the full-frame mask (white = selected)
  "Cut-out"      the extracted region; transparent pixels as a checkerboard
  "Perspective"  the quadrilateral flattened into a rectangle
By default these are mirrored like the main view so they are easy to compare.
Press V to see them in the camera's true orientation (text reads correctly).

Keys (click the main window first):
  M / E / P  toggle mask / extraction / perspective
  O          toggle the blue mask tint and yellow box on the main view
  V          toggle preview orientation (as seen in the main view / true camera)
  F          freeze everything (press again to unfreeze)
  S          save a diagnostic sample to data/selection_samples/ (stays on this Mac):
             the camera frame, the main view, the outputs and the exact numbers
  Q / Esc    quit and print the report

Run from the project folder in macOS Terminal:
    .venv/bin/python scripts/check_selection.py
Analyse saved samples with:
    .venv/bin/python scripts/analyze_selection_sample.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from hand_tracking import (
    CameraConfig,
    CameraManager,
    DetectionConfig,
    HandTracker,
    LandmarkProcessor,
    MediaPipeHandDetector,
    QuadrilateralConfig,
    SelectionConfig,
    build_quadrilateral,
    extract_fingertips,
    make_selection,
    select_points,
)
from hand_tracking.core.coordinates import mirror_pixel, to_int_point

SAVE_DIR = Path(__file__).resolve().parent.parent / "data" / "selection_samples"
PREVIEW_MAX = 480


def checkerboard_composite(bgra: np.ndarray, cell: int = 12) -> np.ndarray:
    h, w = bgra.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where(((yy // cell + xx // cell) % 2)[..., None] == 0, 200, 130).astype(np.uint8)
    board = np.repeat(board, 3, axis=2)
    alpha = bgra[..., 3:4].astype(np.float32) / 255.0
    return (bgra[..., :3] * alpha + board * (1 - alpha)).astype(np.uint8)


def fit(image: np.ndarray, max_side: int = PREVIEW_MAX) -> np.ndarray:
    """Shrink (never stretch) to fit ``max_side``, keeping proportions."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w, 1))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return image


def with_caption(image: np.ndarray, text: str) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    bar = np.zeros((28, max(image.shape[1], 260), 3), np.uint8)
    cv2.putText(bar, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    canvas = np.zeros((image.shape[0] + 28, bar.shape[1], 3), np.uint8)
    canvas[: image.shape[0], : image.shape[1]] = image
    canvas[image.shape[0]:] = bar
    return canvas


def mirrored_poly(vertices: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.array([to_int_point(mirror_pixel(tuple(v), size)) for v in vertices], np.int32)


def save_sample(snapshot: dict, view: np.ndarray, sel_cfg: SelectionConfig) -> str:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    base = SAVE_DIR / stamp
    image, quad, selection = snapshot["image"], snapshot["quad"], snapshot["selection"]
    cv2.imwrite(f"{base}_frame.png", image)          # original, un-mirrored camera frame
    cv2.imwrite(f"{base}_view.png", view)            # what the main window showed
    if selection is not None:
        if selection.mask is not None:
            cv2.imwrite(f"{base}_mask.png", selection.mask)
        if selection.region_bgra is not None and selection.region_bgra.size:
            cv2.imwrite(f"{base}_cutout.png", selection.region_bgra)  # PNG keeps transparency
        if selection.warped is not None:
            cv2.imwrite(f"{base}_perspective.png", selection.warped)
    meta = {
        "frame_size": [image.shape[1], image.shape[0]],
        "fingertips_px": snapshot["tips"],
        "quad_valid": quad.valid,
        "quad_message": quad.message,
        "vertices_px": None if quad.vertices is None else quad.vertices.tolist(),
        "source_order": list(quad.source_order),
        "area_px": quad.area,
        "selection_config": dataclasses.asdict(sel_cfg),
        "bounding_rect": None if selection is None else list(selection.bounding_rect),
        "perspective_shape": None if selection is None or selection.warped is None else list(selection.warped.shape),
        "warp_matrix": None if selection is None or selection.warp_matrix is None else selection.warp_matrix.tolist(),
    }
    Path(f"{base}_meta.json").write_text(json.dumps(meta, indent=2))
    return stamp


def main() -> int:
    quad_cfg = QuadrilateralConfig()
    sel_cfg = SelectionConfig(mask=True, extract_region=True, perspective=True)
    camera = CameraManager(CameraConfig(index=0, width=1280, height=720))
    detector = MediaPipeHandDetector(DetectionConfig(num_hands=2))
    processor, tracker = LandmarkProcessor(), HandTracker()
    camera.open()
    detector.open()

    frames = valid_frames = 0
    sel_ms: list[float] = []
    frozen: dict | None = None
    saved: list[str] = []
    overlay_on, match_view = True, True
    banner, banner_until = "", 0.0
    open_windows: set[str] = set()
    window = "Selection check - O overlay, V orientation, F freeze, S save, Q quit"
    try:
        while True:
            if frozen is None:
                frame = camera.read()
                image = frame.image
                h, w = image.shape[:2]
                out = tracker.update(processor.process(detector.detect(image, frame.timestamp_ms), (w, h)),
                                     frame.timestamp_ms, (w, h))
                tips = extract_fingertips(out.left, out.right)
                points = select_points(tips, quad_cfg.fingertips)
                quad = build_quadrilateral(points, (w, h), quad_cfg)
                frames += 1
                selection = None
                if quad.valid:
                    valid_frames += 1
                    t0 = time.perf_counter()
                    selection = make_selection(image, quad, sel_cfg)
                    sel_ms.append((time.perf_counter() - t0) * 1000)
                snapshot = {
                    "image": image, "quad": quad, "selection": selection,
                    "tips": {f.name: (None if p is None else list(p)) for f, p in
                             zip(quad_cfg.fingertips, points if points is not None else [None] * 4)},
                }
            else:
                snapshot = frozen
            image, quad, selection = snapshot["image"], snapshot["quad"], snapshot["selection"]
            h, w = image.shape[:2]

            display = cv2.flip(image, 1)
            if overlay_on and selection is not None and selection.mask is not None:
                tint = display.copy()
                tint[cv2.flip(selection.mask, 1) > 0] = (255, 120, 0)
                display = cv2.addWeighted(tint, 0.35, display, 0.65, 0)
            if overlay_on and selection is not None:
                x, y, bw, bh = selection.bounding_rect
                cv2.rectangle(display, (w - (x + bw), y), (w - x - 1, y + bh - 1), (0, 255, 255), 1)
            if quad.vertices is not None:
                cv2.polylines(display, [mirrored_poly(quad.vertices, (w, h))], True,
                              (0, 255, 0) if quad.valid else (0, 0, 255), 2)
            cv2.rectangle(display, (0, 0), (w, 50), (0, 0, 0), -1)
            flags = (f"mask {'ON' if sel_cfg.mask else 'off'}  cut-out {'ON' if sel_cfg.extract_region else 'off'}  "
                     f"persp {'ON' if sel_cfg.perspective else 'off'}  |  previews: "
                     f"{'as in this view' if match_view else 'true camera'}")
            cv2.putText(display, f"quad {quad.message}  |  {flags}{'  |  FROZEN' if frozen else ''}",
                        (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            if time.monotonic() < banner_until:
                cv2.rectangle(display, (0, h - 50), (w, h), (0, 120, 0), -1)
                cv2.putText(display, banner, (15, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(window, display)

            def orient(img: np.ndarray) -> np.ndarray:
                return cv2.flip(img, 1) if match_view else img

            wanted = {}
            if selection is not None:
                if selection.mask is not None:
                    wanted["Mask"] = with_caption(fit(orient(selection.mask)), f"full frame {w}x{h}")
                if selection.region_bgra is not None and selection.region_bgra.size:
                    rh, rw = selection.region_bgra.shape[:2]
                    wanted["Cut-out"] = with_caption(fit(orient(checkerboard_composite(selection.region_bgra))),
                                                     f"{rw}x{rh} px (bounding box)")
                if selection.warped is not None:
                    ph, pw = selection.warped.shape[:2]
                    wanted["Perspective"] = with_caption(fit(orient(selection.warped)),
                                                         f"{pw}x{ph} px, w/h {pw / ph:.2f}")
            for name, img in wanted.items():
                cv2.imshow(name, img)
                open_windows.add(name)
            for name in list(open_windows - set(wanted)):
                cv2.destroyWindow(name)
                open_windows.discard(name)

            key = cv2.waitKey(30 if frozen is not None else 1) & 0xFF  # the ONLY key read per loop
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("m"), ord("M")):
                sel_cfg = dataclasses.replace(sel_cfg, mask=not sel_cfg.mask)
            elif key in (ord("e"), ord("E")):
                sel_cfg = dataclasses.replace(sel_cfg, extract_region=not sel_cfg.extract_region)
            elif key in (ord("p"), ord("P")):
                sel_cfg = dataclasses.replace(sel_cfg, perspective=not sel_cfg.perspective)
            elif key in (ord("o"), ord("O")):
                overlay_on = not overlay_on
            elif key in (ord("v"), ord("V")):
                match_view = not match_view
            elif key in (ord("f"), ord("F")):
                frozen = None if frozen is not None else snapshot
            elif key in (ord("s"), ord("S")):
                stamp = save_sample(snapshot, display, sel_cfg)
                saved.append(stamp)
                print(f"Saved sample {stamp} to {SAVE_DIR}")
                banner, banner_until = f"SAVED sample {len(saved)} ({stamp})", time.monotonic() + 2.0
    finally:
        detector.close()
        camera.close()
        cv2.destroyAllWindows()

    print("\n--- Selection report (copy this back) ---")
    print(f"frames: {frames}; frames with a valid quadrilateral: {valid_frames}")
    if sel_ms:
        ordered = sorted(sel_ms)
        print(f"make_selection time (outputs enabled at the time): median {ordered[len(ordered) // 2]:.2f} ms, "
              f"95th percentile {ordered[int(len(ordered) * 0.95) - 1]:.2f} ms over {len(ordered)} frames")
    print(f"final outputs: mask={sel_cfg.mask}, cut-out={sel_cfg.extract_region}, perspective={sel_cfg.perspective}")
    print(f"saved samples: {saved or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
