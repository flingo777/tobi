"""Adapters that join the teams' interfaces together.

Team 1 -> Team 2 -> Team 3 :  EyeTracker
    Team 3's calibration screen asks a tracker for (raw_x, raw_y) every tick.
    EyeTracker answers with Team 2's iris position, read from Team 1's camera
    input (Team 2's FrameSource until Team 1 posts theirs).

Team 3 -> Team 4 :  CalibratedGazeSource
    Team 4's board polls a GazeSource for (x, y, t) in screen pixels.
    CalibratedGazeSource maps the tracker reading through the user's
    calibration and returns (None, None, t) during blinks or lost tracking,
    as Team 4's interface contract asks.
"""

from __future__ import annotations

import base64
import time

import cv2

from teams import dwell_selection
from eye_detection import EyeDetector
from eye_detection.camera import FrameSource
from eye_detection.visualize import draw_detections

PREVIEW_W, PREVIEW_H = 200, 150


class EyeTracker:
    """Team 3's tracker interface (read, status, preview_b64, close) built on Team 2's detector."""

    def __init__(self, camera: int | str = 0, width: int = 640, height: int = 480,
                 preview: bool = True, recorder=None):
        self._source = FrameSource(camera, width=width, height=height)
        self._frames = iter(self._source)
        self.detector = EyeDetector()
        self.preview = preview
        self.recorder = recorder  # optional Team 2 FeatureRecorder: raw per-frame observations
        self.status = "starting"
        self.preview_b64 = None
        self.last = None  # latest EyeFeatures

    def read(self):
        """Grab one frame. Returns the iris position (raw_x, raw_y), or None during blinks / lost tracking."""
        frame = next(self._frames, None)
        if frame is None:
            self.status = "camera error"
            return None
        f = self.detector.process(frame)
        self.last = f
        if self.recorder is not None:
            self.recorder.write(f)

        if not f.face_detected:
            self.status = "no face detected"
        elif f.blink:
            self.status = "eyes closed"
        elif not f.valid:
            self.status = "iris not found"
        else:
            self.status = "tracking OK"

        if self.preview:
            self._make_preview(frame.image, f)
        return f.gaze_ratio if f.valid else None

    def _make_preview(self, image, f):
        img = image.copy()
        draw_detections(img, f)
        img = cv2.resize(cv2.flip(img, 1), (PREVIEW_W, PREVIEW_H))
        ok, png = cv2.imencode(".png", img)
        if ok:
            self.preview_b64 = base64.b64encode(png.tobytes()).decode("ascii")

    def close(self):
        self._source.close()
        self.detector.close()
        if self.recorder is not None:
            self.recorder.close()


class CalibratedGazeSource(dwell_selection.GazeSource):
    """Team 4 GazeSource: tracker reading -> Team 3 mapping -> screen pixels."""

    def __init__(self, tracker, mapping, apply_mapping, width: int, height: int,
                 smoothing: float = 0.35):
        """
        mapping, apply_mapping : the user's calibration and Team 3's apply_mapping().
        smoothing              : exponential smoothing of the cursor, as in Team 3's live
                                 view (0..1, higher = faster but jumpier).
        """
        self.tracker = tracker
        self.mapping = mapping
        self.apply_mapping = apply_mapping
        self.width, self.height = width, height
        self.smoothing = smoothing
        self._pos = None

    def get_sample(self):
        raw = self.tracker.read()
        t = time.monotonic()
        if raw is None:
            self._pos = None
            return None, None, t
        x, y = self.apply_mapping(self.mapping, raw[0], raw[1])
        x = min(max(float(x), 0.0), float(self.width))
        y = min(max(float(y), 0.0), float(self.height))
        if self._pos is None:
            self._pos = (x, y)
        else:
            a = self.smoothing
            self._pos = (a * x + (1 - a) * self._pos[0], a * y + (1 - a) * self._pos[1])
        return self._pos[0], self._pos[1], t
