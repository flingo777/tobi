"""Team 2 (26BCE0341): face, eye, iris and blink detection.

One MediaPipe Face Landmarker pass per frame gives 478 landmarks, including
both iris rings, and a head-pose matrix. Per frame we compute the features in
config.FEATURES:

iris_x, iris_y  iris centre (mean of its 5 ring points) in the eye's own frame:
                x along the corner-to-corner line (0..1), y off that line in eye widths.
                Measured against the eye corners, which barely move, so it is steadier
                than measuring against the eyelids.
open            eyelid gap / eye width. The upper lid follows the eye when looking
                down, which makes this one of the best vertical gaze cues on a webcam.
yaw, pitch      head pose in degrees
face_x/y/scale  where the face is in the image and how close (eye distance / image width)

Both eyes are averaged. A blink is the Eye Aspect Ratio staying below a
per-user threshold for 2+ frames.
"""

from __future__ import annotations

import math
import time

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .config import MODEL_PATH

# Landmark indices in MediaPipe's 478-point mesh ("right"/"left" = the subject's own eyes).
EYES = (  # corners (a, b), lids (top, bottom), iris ring (centre + 4), EAR p1..p6
    {"corners": (33, 133), "lids": (159, 145), "iris": (468, 469, 470, 471, 472),
     "ear": (33, 160, 158, 133, 153, 144)},
    {"corners": (263, 362), "lids": (386, 374), "iris": (473, 474, 475, 476, 477),
     "ear": (362, 385, 387, 263, 373, 380)},
)
EYE_CONTOURS = (
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
)
IRIS_RINGS = ((469, 470, 471, 472), (474, 475, 476, 477))


def eye_aspect_ratio(p: np.ndarray) -> float:
    """(|p2-p6| + |p3-p5|) / (2 |p1-p4|): ~0.3 open, towards 0 closed."""
    horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
    if horizontal < 1e-6:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / horizontal)


def eye_features(p: np.ndarray, eye: dict) -> tuple[float, float, float] | None:
    """(iris_x, iris_y, open) for one eye, in the eye's own rotated frame."""
    a, b = p[eye["corners"][0]], p[eye["corners"][1]]
    if a[0] > b[0]:
        a, b = b, a
    width = float(np.linalg.norm(b - a))
    if width < 1e-6:
        return None
    u = (b - a) / width
    n = np.array([-u[1], u[0]])  # perpendicular, pointing down the face
    iris = p[list(eye["iris"])].mean(axis=0)
    return (float(np.dot(iris - a, u) / width),
            float(np.dot(iris - (a + b) / 2, n) / width),
            float(np.linalg.norm(p[eye["lids"][0]] - p[eye["lids"][1]]) / width))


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

    def process(self, rgb: np.ndarray) -> dict:
        """Analyse one RGB frame. Returns a dict: face, blink, valid, features, raw, points."""
        ms = max(int(time.monotonic() * 1000), self._last_ms + 1)  # VIDEO mode needs rising timestamps
        self._last_ms = ms
        result = self._landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
        if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
            self.blink.update(None)
            return {"face": False, "blink": False, "valid": False, "features": None, "raw": {}, "points": None}

        h, w = rgb.shape[:2]
        p = np.array([(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]])
        ear = float(np.mean([eye_aspect_ratio(p[list(e["ear"])]) for e in EYES]))
        blinking = self.blink.update(ear)
        per_eye = [f for f in (eye_features(p, e) for e in EYES) if f is not None]

        matrices = result.facial_transformation_matrixes
        yaw, pitch, roll = head_angles(matrices[0]) if matrices else (0.0, 0.0, 0.0)
        centres = [(p[e["corners"][0]] + p[e["corners"][1]]) / 2 for e in EYES]
        face_x, face_y = (centres[0] + centres[1]) / 2 / np.array([w, h])
        face_scale = float(np.linalg.norm(centres[0] - centres[1]) / w)

        raw = {"ear": round(ear, 4), "yaw": round(yaw, 2), "pitch": round(pitch, 2), "roll": round(roll, 2),
               "face_x": round(float(face_x), 4), "face_y": round(float(face_y), 4),
               "face_scale": round(face_scale, 4)}
        out = {"face": True, "blink": blinking, "valid": False, "features": None, "raw": raw, "points": p}
        if len(per_eye) < 2 or blinking:
            return out
        ix, iy, op = np.mean(per_eye, axis=0)
        raw.update(iris_x=round(float(ix), 4), iris_y=round(float(iy), 4), open=round(float(op), 4))
        out["valid"] = True
        out["features"] = (float(ix), float(iy), float(op), yaw, pitch, float(face_x), float(face_y), face_scale)
        return out

    def close(self) -> None:
        self._landmarker.close()
