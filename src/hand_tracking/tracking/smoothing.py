"""Smoothing filters for landmark coordinates.

Each filter smooths a NumPy array of any shape element-wise (the tracker uses a
``(21, 3)`` array of normalized x, y, z per hand) and uses real timestamps, so
it behaves the same at 15 or 30 FPS.

Choice (see docs/architecture.md, Phase 2 notes):
  * ``OneEuroFilter`` (default) — Casiez, Roussel & Vogel, "1€ Filter: A Simple
    Speed-based Low-pass Filter for Noisy Input in Interactive Systems", CHI 2012.
    A low-pass filter whose cutoff rises with speed: heavy smoothing when the
    hand is still (removes jitter), light smoothing when it moves fast (little
    lag). O(n) per frame, no matrices.
  * ``EmaFilter`` — fixed exponential moving average; simple but always trades
    jitter against lag.
  * ``PassThroughFilter`` — no smoothing.
  A Kalman filter was considered and not used: it needs a motion model and
  noise covariances tuned per setup, for little gain over One Euro here.

Units: with normalized coordinates, speed is in frame-widths per second, so
``beta`` is larger than values quoted for pixel coordinates.
"""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from hand_tracking.core.configuration import SmoothingConfig


class Filter(Protocol):
    def __call__(self, value: np.ndarray, t_s: float) -> np.ndarray: ...
    def reset(self) -> None: ...


def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Element-wise One Euro filter."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 40.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, value: np.ndarray, t_s: float) -> np.ndarray:
        x = np.asarray(value, dtype=np.float64)
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t_s
            return x.copy()
        dt = t_s - self._t
        if dt <= 0:  # repeated or out-of-order timestamp: keep the last output
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x
        self._x, self._dx, self._t = x_hat, dx_hat, t_s
        return x_hat.copy()


class EmaFilter:
    """Exponential moving average: ``y = alpha * x + (1 - alpha) * y_prev``."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self._y: np.ndarray | None = None

    def __call__(self, value: np.ndarray, t_s: float) -> np.ndarray:
        x = np.asarray(value, dtype=np.float64)
        self._y = x.copy() if self._y is None else self.alpha * x + (1.0 - self.alpha) * self._y
        return self._y.copy()


class PassThroughFilter:
    """Returns its input unchanged (as a float64 copy)."""

    def reset(self) -> None:
        pass

    def __call__(self, value: np.ndarray, t_s: float) -> np.ndarray:
        return np.array(value, dtype=np.float64, copy=True)


def make_filter(config: SmoothingConfig) -> Filter:
    if config.method == "one_euro":
        return OneEuroFilter(config.min_cutoff, config.beta, config.d_cutoff)
    if config.method == "ema":
        return EmaFilter(config.alpha)
    return PassThroughFilter()
