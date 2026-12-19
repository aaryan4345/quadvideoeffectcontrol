"""Synthetic hands and detections for tests (no MediaPipe, no webcam)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

# Rough open-hand layout in "hand units" (wrist at origin, fingers pointing up = -y).
# Each finger: base angle (degrees from straight up) and four joint distances.
_FINGERS = [
    (-55, [0.18, 0.32, 0.44, 0.54]),  # thumb: CMC, MCP, IP, TIP
    (-15, [0.42, 0.62, 0.74, 0.84]),  # index: MCP, PIP, DIP, TIP
    (0, [0.42, 0.65, 0.79, 0.90]),    # middle
    (15, [0.40, 0.60, 0.72, 0.82]),   # ring
    (30, [0.36, 0.52, 0.61, 0.69]),   # pinky
]


def hand_landmarks(center=(0.5, 0.6), size=0.3, rotation_deg=0.0, mirror=False, z_step=-0.01) -> np.ndarray:
    """A ``(21, 3)`` normalized landmark array shaped like an open hand.

    ``center`` is the wrist position, ``size`` the hand length as a fraction of
    the frame, ``rotation_deg`` rotates the whole hand, ``mirror`` flips it
    (a left hand vs a right hand as seen by the camera).
    """
    points = np.zeros((21, 3), dtype=np.float32)
    rot = math.radians(rotation_deg)
    for finger_index, (angle, distances) in enumerate(_FINGERS):
        a = math.radians(angle * (-1 if mirror else 1))
        for joint, distance in enumerate(distances):
            x, y = distance * math.sin(a), -distance * math.cos(a)
            xr = x * math.cos(rot) - y * math.sin(rot)
            yr = x * math.sin(rot) + y * math.cos(rot)
            i = 1 + finger_index * 4 + joint
            points[i] = (center[0] + xr * size, center[1] + yr * size, z_step * (joint + 1))
    points[0] = (center[0], center[1], 0.0)
    return points


def detection(label="Left", score=0.95, **kwargs) -> SimpleNamespace:
    """An object shaped like ``RawDetection``."""
    return SimpleNamespace(
        label=label,
        score=score,
        landmarks=hand_landmarks(**kwargs),
        world_landmarks=np.zeros((21, 3), dtype=np.float32),
        visibility=None,
        presence=None,
    )


def user_left(**kwargs) -> SimpleNamespace:
    """The user's left hand in an un-mirrored frame: appears on the image's right side."""
    kwargs.setdefault("center", (0.7, 0.7))
    return detection("Left", **kwargs)


def user_right(**kwargs) -> SimpleNamespace:
    """The user's right hand in an un-mirrored frame: appears on the image's left side."""
    kwargs.setdefault("center", (0.3, 0.7))
    return detection("Right", mirror=True, **kwargs)


class FakeHandDetector:
    """Follows the ``HandDetector`` protocol; returns scripted detections.

    ``script`` is either a list (one entry per call: a list of detections; the
    last entry repeats) or a callable ``(call_index, frame) -> detections``.
    Every call is recorded in ``calls`` as ``(timestamp_ms, color_order, frame_shape)``.
    """

    def __init__(self, script=None):
        self.script = script if script is not None else [[]]
        self.calls: list[tuple] = []
        self.opened = 0
        self.closed = 0
        self._open = False

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self._open = True
        self.opened += 1

    def close(self) -> None:
        if self._open:
            self.closed += 1
        self._open = False

    def detect(self, frame, timestamp_ms=None, color_order="bgr"):
        index = len(self.calls)
        self.calls.append((timestamp_ms, color_order, frame.shape))
        if callable(self.script):
            return list(self.script(index, frame))
        return list(self.script[min(index, len(self.script) - 1)])
