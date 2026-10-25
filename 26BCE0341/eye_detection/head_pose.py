"""[G] Head pose from MediaPipe's facial transformation matrix."""

from __future__ import annotations

import math

import numpy as np


def euler_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """Return (yaw, pitch, roll) in degrees from a 4x4 (or 3x3) rotation matrix."""
    r = np.asarray(m)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:  # gimbal lock
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)
