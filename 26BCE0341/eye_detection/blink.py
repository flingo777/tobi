"""[F] Blink detection using the Eye Aspect Ratio (EAR).

EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)
An open eye has EAR ~0.25-0.35; it drops towards 0 when the lids close.
A blink is reported once EAR stays below the threshold for `min_frames`
consecutive frames, which filters out single-frame landmark noise.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def eye_aspect_ratio(p: np.ndarray) -> float:
    """p: (6, 2) array of points p1..p6."""
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
    return float(vertical / horizontal) if horizontal > 1e-6 else 0.0


class BlinkDetector:
    def __init__(self, threshold: float = 0.18, min_frames: int = 2,
                 adaptive: bool = False, ratio: float = 0.75, window: int = 150):
        """
        threshold : fixed EAR threshold (used directly unless adaptive=True).
        adaptive  : derive threshold per user as `ratio` x their typical open-eye
                    EAR (80th percentile of the last `window` frames).
        """
        self._fixed = threshold
        self.min_frames = min_frames
        self.adaptive = adaptive
        self.ratio = ratio
        self._history: deque[float] = deque(maxlen=window)
        self._closed_frames = 0
        self._closed_since: float | None = None
        self.blink_count = 0
        self.last_blink_duration: float | None = None

    @property
    def threshold(self) -> float:
        if self.adaptive and len(self._history) >= 30:
            open_ear = float(np.percentile(self._history, 80))
            return float(np.clip(open_ear * self.ratio, 0.12, 0.30))
        return self._fixed

    def update(self, ear: float | None, timestamp: float) -> bool:
        """Feed one frame's EAR (None = no face). Returns True while blinking."""
        if ear is None:
            self._closed_frames = 0
            self._closed_since = None
            return False

        closed = ear < self.threshold
        self._history.append(ear)
        if closed:
            if self._closed_frames == 0:
                self._closed_since = timestamp
            self._closed_frames += 1
        else:
            if self._closed_frames >= self.min_frames:
                self.blink_count += 1
                if self._closed_since is not None:
                    self.last_blink_duration = timestamp - self._closed_since
            self._closed_frames = 0
            self._closed_since = None
        return self._closed_frames >= self.min_frames
