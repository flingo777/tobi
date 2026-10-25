"""[B]+[C] Face detection and facial landmarks.

Two backends:
* FaceMeshDetector - MediaPipe Face Landmarker: 478 landmarks incl. iris (primary).
* HaarDetector     - classical OpenCV Viola-Jones cascades (baseline for comparison).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .schema import Box

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class FaceMesh:
    points: np.ndarray  # (478, 2) pixel coordinates
    transform: np.ndarray | None  # 4x4 facial transformation matrix (head pose)

    @property
    def box(self) -> Box:
        x0, y0 = self.points.min(axis=0)
        x1, y1 = self.points.max(axis=0)
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


class FaceMeshDetector:
    def __init__(self, model_path: Path | str = MODELS_DIR / "face_landmarker.task",
                 max_faces: int = 2):
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def detect(self, rgb: np.ndarray) -> FaceMesh | None:
        """Return the largest face in the frame, or None."""
        # VIDEO mode needs strictly increasing timestamps.
        ts_ms = max(int(time.monotonic() * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts_ms)
        if not result.face_landmarks:
            return None

        h, w = rgb.shape[:2]
        faces = [np.array([(p.x * w, p.y * h) for p in face], dtype=np.float64)
                 for face in result.face_landmarks]
        areas = [np.prod(f.max(axis=0) - f.min(axis=0)) for f in faces]
        i = int(np.argmax(areas))
        matrices = result.facial_transformation_matrixes
        transform = np.asarray(matrices[i]) if matrices else None
        return FaceMesh(points=faces[i], transform=transform)

    def close(self) -> None:
        self._landmarker.close()


@dataclass
class HaarResult:
    face_box: Box
    eye_boxes: list[Box]  # sorted left-to-right in the image


class HaarDetector:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self._face = cv2.CascadeClassifier(str(models_dir / "haarcascade_frontalface_default.xml"))
        self._eye = cv2.CascadeClassifier(str(models_dir / "haarcascade_eye_tree_eyeglasses.xml"))
        if self._face.empty() or self._eye.empty():
            raise FileNotFoundError(f"Haar cascade files missing in {models_dir}")

    def detect(self, gray: np.ndarray) -> HaarResult | None:
        gray = cv2.equalizeHist(gray)
        faces = self._face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

        # Eyes are in the upper half of the face.
        roi = gray[y:y + h // 2, x:x + w]
        eyes = self._eye.detectMultiScale(roi, scaleFactor=1.05, minNeighbors=4,
                                          minSize=(w // 8, w // 8))
        # Keep the two largest, then order by image x.
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        eye_boxes = sorted(((int(x + ex), int(y + ey), int(ew), int(eh)) for ex, ey, ew, eh in eyes),
                           key=lambda b: b[0])
        return HaarResult(face_box=(int(x), int(y), int(w), int(h)), eye_boxes=eye_boxes)

    def close(self) -> None:
        pass
