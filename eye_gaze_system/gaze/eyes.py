"""Team 2 (26BCE0341): face, eye, iris and blink detection.

One MediaPipe Face Landmarker pass per frame gives 478 landmarks, including
both irises, and a head-pose matrix. From those we compute:

* iris position inside each eye, in the eye's own rotated frame
  (x: 0 = image-left corner .. 1 = image-right corner, y: 0 = upper lid .. 1 = lower lid)
* blink, from the Eye Aspect Ratio (EAR) staying low for a few frames
* head pose (yaw, pitch, roll) and where the face is in the image

The calibration model uses all of them as features, so small head movements
are compensated instead of being read as eye movement.
"""

from __future__ import annotations

import math
import time

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .config import MODEL_PATH

# Landmark indices in MediaPipe's 478-point mesh ("right"/"left" = the subject's own eyes).
RIGHT_EAR = (33, 160, 158, 133, 153, 144)       # p1..p6 as in Soukupova & Cech (2016)
LEFT_EAR = (362, 385, 387, 263, 373, 380)
RIGHT_CORNERS, LEFT_CORNERS = (33, 133), (263, 362)
RIGHT_LIDS, LEFT_LIDS = (159, 145), (386, 374)
IRIS_CENTRES = (468, 473)
EYE_OUTLINE = (33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380)

FEATURE_NAMES = ("iris_x", "iris_y", "yaw", "pitch", "face_x", "face_y", "face_scale")


def eye_aspect_ratio(p: np.ndarray) -> float:
    """(|p2-p6| + |p3-p5|) / (2 |p1-p4|): ~0.3 open, towards 0 closed."""
    horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
    if horizontal < 1e-6:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / horizontal)


def iris_in_eye(iris, corner_a, corner_b, lid_top, lid_bottom) -> tuple[float, float] | None:
    """Iris position in the eye's own frame, robust to head roll and face distance."""
    if corner_a[0] > corner_b[0]:
        corner_a, corner_b = corner_b, corner_a
    axis = corner_b - corner_a
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    u = axis / length
    n = np.array([-u[1], u[0]])
    top, bottom = float(np.dot(lid_top - corner_a, n)), float(np.dot(lid_bottom - corner_a, n))
    if bottom - top < 0.05 * length:  # lids touching: eye closed
        return None
    rx = float(np.dot(iris - corner_a, u) / length)
    ry = float((np.dot(iris - corner_a, n) - top) / (bottom - top))
    return rx, ry


def head_angles(m: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from MediaPipe's facial transformation matrix."""
    r = np.asarray(m)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    yaw = math.atan2(-r[2, 0], sy)
    if sy > 1e-6:
        pitch, roll = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
    else:
        pitch, roll = math.atan2(-r[1, 2], r[1, 1]), 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


class BlinkDetector:
    """Blink = EAR below a per-user threshold for at least `min_frames` frames.

    The threshold adapts to the user: 70 % of their typical open-eye EAR
    (80th percentile of recent frames), kept between 0.12 and 0.25.
    """

    def __init__(self, threshold: float = 0.18, min_frames: int = 2, window: int = 300):
        self.default = threshold
        self.min_frames = min_frames
        self._history: list[float] = []
        self._window = window
        self._closed = 0
        self.count = 0

    @property
    def threshold(self) -> float:
        if len(self._history) < 30:
            return self.default
        return float(np.clip(0.7 * np.percentile(self._history, 80), 0.12, 0.25))

    def update(self, ear: float | None) -> bool:
        if ear is None:
            self._closed = 0
            return False
        if ear < self.threshold:
            self._closed += 1
        else:
            if self._closed >= self.min_frames:
                self.count += 1
            self._closed = 0
            self._history.append(ear)
            del self._history[:-self._window]
        return self._closed >= self.min_frames


class EyeTracker:
    def __init__(self, model_path=MODEL_PATH):
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1
        self.blink = BlinkDetector()
        self.points: np.ndarray | None = None  # last landmarks, for the preview

    def process(self, rgb: np.ndarray) -> dict:
        """Analyse one RGB frame. Returns a dict: face, blink, valid, features, raw."""
        ms = max(int(time.monotonic() * 1000), self._last_ms + 1)  # VIDEO mode needs rising timestamps
        self._last_ms = ms
        result = self._landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
        if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
            self.points = None
            self.blink.update(None)
            return {"face": False, "blink": False, "valid": False, "features": None, "raw": {}}

        h, w = rgb.shape[:2]
        p = np.array([(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]])
        self.points = p
        ear = (eye_aspect_ratio(p[list(RIGHT_EAR)]) + eye_aspect_ratio(p[list(LEFT_EAR)])) / 2
        blinking = self.blink.update(ear)

        eyes = []
        for corners, lids in ((RIGHT_CORNERS, RIGHT_LIDS), (LEFT_CORNERS, LEFT_LIDS)):
            centre = (p[corners[0]] + p[corners[1]]) / 2
            iris = min((p[i] for i in IRIS_CENTRES), key=lambda q: np.linalg.norm(q - centre))
            eyes.append((iris_in_eye(iris, p[corners[0]], p[corners[1]], p[lids[0]], p[lids[1]]), centre))
        ratios = [r for r, _ in eyes if r is not None]

        matrices = result.facial_transformation_matrixes
        yaw, pitch, roll = head_angles(matrices[0]) if matrices else (0.0, 0.0, 0.0)
        (rc, lc) = (eyes[0][1], eyes[1][1])
        face_x, face_y = (rc + lc) / 2 / np.array([w, h])
        face_scale = float(np.linalg.norm(rc - lc) / w)

        raw = {"ear": round(ear, 4), "yaw": round(yaw, 2), "pitch": round(pitch, 2), "roll": round(roll, 2),
               "face_x": round(float(face_x), 4), "face_y": round(float(face_y), 4),
               "face_scale": round(face_scale, 4)}
        if not ratios or blinking:
            return {"face": True, "blink": blinking, "valid": False, "features": None, "raw": raw}

        ix, iy = np.mean(ratios, axis=0)
        raw.update(iris_x=round(float(ix), 4), iris_y=round(float(iy), 4))
        features = (float(ix), float(iy), yaw, pitch, float(face_x), float(face_y), face_scale)
        return {"face": True, "blink": False, "valid": True, "features": features, "raw": raw}

    def close(self) -> None:
        self._landmarker.close()
