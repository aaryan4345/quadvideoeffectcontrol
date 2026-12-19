"""Check saved selection samples (from check_selection.py, key S) with exact numbers.

For each sample it:
  * rebuilds the quadrilateral and selection from the saved camera frame and
    fingertip positions, and checks the saved outputs are identical;
  * checks the mask against an independent pixel-by-pixel reference;
  * checks every opaque cut-out pixel equals the camera pixel at the same place;
  * reports edge lengths and the perspective output's proportions;
  * writes ``<stamp>_diagnostic.png``: the camera frame (un-mirrored) with the
    quadrilateral (green), the mask's boundary (blue) and the bounding box
    (yellow), plus a 3x zoom of the bounding box.

Usage (from the project folder):
    .venv/bin/python scripts/analyze_selection_sample.py            # all samples
    .venv/bin/python scripts/analyze_selection_sample.py 20261217_153000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from hand_tracking import QuadrilateralConfig, SelectionConfig, build_quadrilateral, make_selection

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "selection_samples"


def reference_mask(vertices: np.ndarray, width: int, height: int) -> np.ndarray:
    """Independent even-odd test of every pixel centre (slow but simple)."""
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = xx + 0.5, yy + 0.5
    inside = np.zeros((height, width), bool)
    n = len(vertices)
    for i in range(n):
        a, b = vertices[i], vertices[(i + 1) % n]
        crosses = ((a[1] <= cy) & (cy < b[1])) | ((b[1] <= cy) & (cy < a[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a[0] + (cy - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        inside ^= crosses & (cx < x)
    return inside


def load(path: Path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imread(str(path), flags) if path.exists() else None


def analyze(stamp: str) -> bool:
    base = SAMPLE_DIR / stamp
    meta = json.loads(Path(f"{base}_meta.json").read_text())
    frame = load(Path(f"{base}_frame.png"), cv2.IMREAD_COLOR)
    print(f"\n=== sample {stamp} ===")
    print(f"frame {meta['frame_size']}, quad: {meta['quad_message']}, area {meta['area_px']:,.0f} px²")
    if meta["vertices_px"] is None:
        print("no quadrilateral in this sample (fingertips missing) — nothing to check")
        return True
    ok = True
    vertices = np.array(meta["vertices_px"])
    height, width = frame.shape[:2]

    # 1. Rebuild from the saved fingertip positions.
    tips = [None if p is None else tuple(p) for p in meta["fingertips_px"].values()]
    quad = build_quadrilateral(tips, (width, height), QuadrilateralConfig())
    same_vertices = quad.vertices is not None and np.allclose(quad.vertices, vertices)
    print(f"[{'OK' if same_vertices else 'FAIL'}] rebuilt quadrilateral matches saved vertices")
    ok &= same_vertices

    cfg = SelectionConfig(mask=True, extract_region=True, perspective=True)
    sel = make_selection(frame, quad, cfg) if quad.valid else None

    # 2. Mask against the reference.
    saved_mask = load(Path(f"{base}_mask.png"), cv2.IMREAD_GRAYSCALE)
    ref = reference_mask(vertices, width, height)
    if saved_mask is not None:
        diff = int(((saved_mask > 0) != ref).sum())
        print(f"[{'OK' if diff == 0 else 'FAIL'}] saved mask vs pixel-centre reference: {diff} differing pixels "
              f"(mask {int((saved_mask > 0).sum()):,} px, polygon area {meta['area_px']:,.0f} px²)")
        ok &= diff == 0

    # 3. Cut-out pixels equal camera pixels.
    cutout = load(Path(f"{base}_cutout.png"))
    if cutout is not None:
        x, y, w, h = meta["bounding_rect"]
        same_shape = cutout.shape[:2] == (h, w)
        alpha = cutout[..., 3] > 0
        pixels_ok = same_shape and np.array_equal(cutout[..., :3][alpha], frame[y:y + h, x:x + w][alpha])
        alpha_ok = same_shape and np.array_equal(alpha, ref[y:y + h, x:x + w])
        print(f"[{'OK' if pixels_ok else 'FAIL'}] cut-out {w}x{h} at ({x},{y}): opaque pixels equal the camera pixels")
        print(f"[{'OK' if alpha_ok else 'FAIL'}] cut-out transparency matches the quadrilateral")
        ok &= pixels_ok and alpha_ok

    # 4. Perspective proportions.
    edges = [float(np.linalg.norm(vertices[(i + 1) % 4] - vertices[i])) for i in range(4)]
    print(f"edges (top, right, bottom, left as ordered): {', '.join(f'{e:.0f}' for e in edges)} px")
    print(f"opposite-edge ratios: top/bottom {edges[0] / edges[2]:.2f}, left/right {edges[3] / edges[1]:.2f} "
          "(1.00 = parallel-ish sides; far from 1 = strong trapezoid, the warp stretches the short side)")
    if meta["perspective_shape"]:
        ph, pw = meta["perspective_shape"][:2]
        print(f"perspective output {pw}x{ph} px, width/height {pw / ph:.2f}")
    if sel is not None and sel.warped is not None:
        saved_warp = load(Path(f"{base}_perspective.png"), cv2.IMREAD_COLOR)
        if saved_warp is not None:
            same = saved_warp.shape == sel.warped.shape and np.array_equal(saved_warp, sel.warped)
            print(f"[{'OK' if same else 'FAIL'}] saved perspective equals a fresh recomputation")
            ok &= same

    # 5. Diagnostic picture.
    diag = frame.copy()
    contours, _ = cv2.findContours(ref.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(diag, contours, -1, (255, 80, 0), 1)
    cv2.polylines(diag, [np.round(vertices).astype(np.int32)], True, (0, 255, 0), 1)
    if meta["bounding_rect"]:
        x, y, w, h = meta["bounding_rect"]
        cv2.rectangle(diag, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), 1)
        zoom = cv2.resize(diag[y:y + h, x:x + w], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f"{base}_diagnostic_zoom.png", zoom)
    cv2.imwrite(f"{base}_diagnostic.png", diag)
    print(f"wrote {stamp}_diagnostic.png (camera orientation, NOT mirrored) and {stamp}_diagnostic_zoom.png")
    return ok


def main() -> int:
    stamps = sys.argv[1:] or sorted({p.name.split("_meta")[0] for p in SAMPLE_DIR.glob("*_meta.json")})
    if not stamps:
        print(f"No samples in {SAMPLE_DIR}. Run check_selection.py and press S.")
        return 1
    results = [analyze(s) for s in stamps]
    print(f"\n{sum(results)}/{len(results)} samples passed every check")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
