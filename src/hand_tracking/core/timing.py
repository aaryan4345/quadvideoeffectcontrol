"""Small timing helpers used for per-stage performance metrics."""

from __future__ import annotations

import time
from collections import deque


def now_ms() -> float:
    """High-resolution monotonic time in milliseconds (for durations)."""
    return time.perf_counter() * 1000.0


class FpsMeter:
    """Frames per second over the last ``window`` calls to ``tick()`` (wall clock)."""

    def __init__(self, window: int = 30) -> None:
        if window < 2:
            raise ValueError("window must be at least 2")
        self._times: deque[float] = deque(maxlen=window)

    def tick(self, t_ms: float | None = None) -> float | None:
        self._times.append(now_ms() if t_ms is None else t_ms)
        return self.fps

    @property
    def fps(self) -> float | None:
        if len(self._times) < 2:
            return None
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) * 1000.0 / span if span > 0 else None

    def reset(self) -> None:
        self._times.clear()
