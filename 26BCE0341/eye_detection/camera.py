"""Minimal frame source.

A stand-in for Team 1's input module so this module can be developed and
demoed on its own. Team 1's real module only needs to yield the same `Frame`.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import cv2

from .schema import Frame


class FrameSource:
    def __init__(self, source: int | str = 0, width: int = 1280, height: int = 720):
        """source: webcam index, or path to a recorded video (replayed for repeatable tests)."""
        self.is_file = isinstance(source, str)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source {source!r}")
        if not self.is_file:
            # Many webcams only deliver HD in MJPG; the default YUYV caps out at 640x480.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._start = time.time()

    def __iter__(self) -> Iterator[Frame]:
        frame_id = 0
        while True:
            ok, image = self.cap.read()
            if not ok:
                return
            frame_id += 1
            if self.is_file:
                ts = self._start + self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            else:
                ts = time.time()
            yield Frame(image=image, timestamp=ts, frame_id=frame_id)

    def close(self) -> None:
        self.cap.release()
