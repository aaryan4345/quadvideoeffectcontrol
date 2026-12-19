"""Offline smoothing analysis on a recorded session (see record_session.py).

Replays the recorded raw detections through LandmarkProcessor + HandTracker
with many smoothing settings and measures, on the 10 fingertips:

  still   noise   = RMS of the second difference / sqrt(6): estimates random
                    jitter (px) while ignoring slow drift of a not-quite-still hand.
          move    = RMS frame-to-frame movement (includes real drift).
  slow/fast lag   = mean distance (px) between the output and a lag-free
                    reference (3-frame centred average of the raw positions).
  dropout         = lengths of detection gaps per hand, to choose hold_frames.

Every setting is replayed on the SAME recorded data, so results are directly
comparable (unlike separate live recordings).

Usage:
    .venv/bin/python scripts/analyze_smoothing.py data/sessions/<file>.json.gz [--max-fast-lag 12]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hand_tracking import HandSide, HandTracker, LandmarkProcessor, PointStatus, SmoothingConfig

TIPS = (4, 8, 12, 16, 20)


def load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def replay(frames: list, frame_size, config: SmoothingConfig):
    """Return per side: (timestamps, raw (n,5,2) px or nan, smoothed (n,5,2) px or nan, fresh mask)."""
    processor, tracker = LandmarkProcessor(), HandTracker(config)
    n = len(frames)
    out = {side: (np.full((n, 5, 2), np.nan), np.full((n, 5, 2), np.nan)) for side in HandSide}
    for i, frame in enumerate(frames):
        dets = [SimpleNamespace(label=h["label"], score=h["score"], landmarks=np.array(h["lm"], dtype=np.float32),
                                world_landmarks=None, visibility=None, presence=None) for h in frame["hands"]]
        result = tracker.update(processor.process(dets, frame_size), int(frame["t"]), frame_size)
        for side in HandSide:
            hand = result.hand(side)
            raw = result.raw_left if side is HandSide.LEFT else result.raw_right
            if hand is not None and hand.status is PointStatus.FRESH and raw is not None:
                out[side][0][i] = [raw.landmarks[t].pixel for t in TIPS]
                out[side][1][i] = [hand.landmarks[t].pixel for t in TIPS]
    return out


def frame_step_rms(series: np.ndarray) -> float:
    steps = np.linalg.norm(np.diff(series, axis=0), axis=2)  # (n-1, 5)
    steps = steps[~np.isnan(steps).any(axis=1)]
    return float(np.sqrt((steps ** 2).mean())) if len(steps) else float("nan")


def noise_second_difference(series: np.ndarray) -> float:
    """Noise estimate that ignores steady drift: RMS of x[t+1] - 2x[t] + x[t-1].

    For white noise of standard deviation s per axis this equals s * sqrt(6) per
    axis, so the value is divided by sqrt(6) to report s (in px, per axis),
    while slow, smooth hand motion contributes almost nothing.
    """
    second = series[2:] - 2 * series[1:-1] + series[:-2]  # (n-2, 5, 2)
    second = second[~np.isnan(second).any(axis=(1, 2))]
    return float(np.sqrt((second ** 2).mean()) / np.sqrt(6)) if len(second) else float("nan")


def lag_vs_reference(raw: np.ndarray, smooth: np.ndarray) -> float:
    ref = (raw[:-2] + raw[1:-1] + raw[2:]) / 3.0  # centred, so no lag
    dist = np.linalg.norm(smooth[1:-1] - ref, axis=2)
    dist = dist[~np.isnan(dist).any(axis=1)]
    return float(dist.mean()) if len(dist) else float("nan")


def metrics(session: dict, config: SmoothingConfig) -> dict:
    size = tuple(session["frame_size"])
    result = {}
    for name, frames in session["segments"].items():
        replayed = replay(frames, size, config)
        if name == "still":
            raws = [frame_step_rms(r) for r, _ in replayed.values()]
            smooths = [frame_step_rms(s) for _, s in replayed.values()]
            result["still_raw"] = float(np.nanmean(raws))
            result["still"] = float(np.nanmean(smooths))
            result["noise_raw"] = float(np.nanmean([noise_second_difference(r) for r, _ in replayed.values()]))
            result["noise"] = float(np.nanmean([noise_second_difference(s) for _, s in replayed.values()]))
        elif name in ("slow", "fast"):
            result[name] = float(np.nanmean([lag_vs_reference(r, s) for r, s in replayed.values()]))
            result[f"{name}_motion"] = float(np.nanmean([frame_step_rms(r) for r, _ in replayed.values()]))
    return result


def gap_lengths(session: dict) -> Counter:
    """Lengths (frames) of gaps where a hand label disappears and comes back."""
    gaps: Counter = Counter()
    for frames in session["segments"].values():
        for label in ("Left", "Right"):
            present = [any(h["label"] == label for h in f["hands"]) for f in frames]
            run = 0
            seen = False
            for p in present:
                if p:
                    if seen and run:
                        gaps[run] += 1
                    seen, run = True, 0
                elif seen:
                    run += 1
    return gaps


def candidates():
    yield SmoothingConfig(method="none")
    for alpha in (0.3, 0.5, 0.7):
        yield SmoothingConfig(method="ema", alpha=alpha)
    for min_cutoff in (0.3, 0.5, 1.0, 2.0):
        for beta in (5.0, 10.0, 20.0, 40.0, 80.0):
            yield SmoothingConfig(method="one_euro", min_cutoff=min_cutoff, beta=beta)


def label(cfg: SmoothingConfig) -> str:
    if cfg.method == "one_euro":
        return f"one_euro min_cutoff={cfg.min_cutoff:<4} beta={cfg.beta:<5}"
    if cfg.method == "ema":
        return f"ema alpha={cfg.alpha}"
    return "none"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--max-fast-lag", type=float, default=12.0, help="px; limit used to pick a recommendation")
    args = parser.parse_args()
    session = load(args.session)
    counts = {k: len(v) for k, v in session["segments"].items()}
    print(f"session {args.session.name}: frame size {session['frame_size']}, frames per segment {counts}")

    rows = [(cfg, metrics(session, cfg)) for cfg in candidates()]
    first = rows[0][1]
    print(f"raw: still noise {first.get('noise_raw', float('nan')):.2f} px (2nd-difference estimate); "
          f"still frame-to-frame movement {first.get('still_raw', float('nan')):.2f} px/frame; "
          f"slow motion {first.get('slow_motion', float('nan')):.1f} px/frame; "
          f"fast motion {first.get('fast_motion', float('nan')):.1f} px/frame\n")
    print(f"{'setting':<40} {'still noise':>11} {'still move':>11} {'slow lag':>9} {'fast lag':>9}")
    for cfg, m in rows:
        print(f"{label(cfg):<40} {m.get('noise', float('nan')):>9.2f}px {m.get('still', float('nan')):>9.2f}px "
              f"{m.get('slow', float('nan')):>7.1f}px {m.get('fast', float('nan')):>7.1f}px")

    ok = [(cfg, m) for cfg, m in rows if m.get("fast", np.inf) <= args.max_fast_lag and "still" in m]
    if ok:
        best_cfg, best = min(ok, key=lambda r: (r[1]["noise"], r[1].get("slow", 0)))
        print(f"\nRecommended (lowest still noise with fast lag <= {args.max_fast_lag:g} px): {label(best_cfg)}"
              f" -> noise {best['noise']:.2f}px, slow lag {best.get('slow', float('nan')):.1f}px, "
              f"fast lag {best['fast']:.1f}px")
    else:
        print(f"\nNo setting met fast lag <= {args.max_fast_lag:g} px (or segments missing).")

    gaps = gap_lengths(session)
    if gaps:
        total = sum(gaps.values())
        print("\ndetection gaps (frames a hand was missing before reappearing): "
              + ", ".join(f"{k}:{gaps[k]}" for k in sorted(gaps)))
        for hold in (1, 2, 3, 5):
            covered = sum(v for k, v in gaps.items() if k <= hold)
            print(f"  hold_frames={hold} would bridge {covered}/{total} gaps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
