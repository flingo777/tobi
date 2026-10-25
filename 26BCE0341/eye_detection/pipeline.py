"""[H] EyeDetector - the single entry point other teams call.

    detector = EyeDetector()
    features = detector.process(frame)      # Frame -> EyeFeatures
    if features.valid:
        use(features.gaze_ratio)
"""

from __future__ import annotations

import numpy as np

from . import landmarks as L
from .blink import BlinkDetector, eye_aspect_ratio
from .face_detector import FaceMesh, FaceMeshDetector, HaarDetector
from .head_pose import euler_from_matrix
from .iris import bounding_box, iris_from_ring, iris_ratio, pupil_by_threshold
from .preprocess import prepare
from .schema import EyeData, EyeFeatures, Frame, Point

BACKENDS = ("mediapipe", "haar")


class EyeDetector:
    def __init__(self, backend: str = "mediapipe", blink_threshold: float = 0.18,
                 adaptive_blink: bool = False, clahe: bool = False, smoothing: float = 0.3):
        """
        backend    : "mediapipe" (landmarks + iris + blink) or "haar" (classical baseline).
        smoothing  : exponential smoothing of gaze_ratio, 0 = off, closer to 1 = smoother
                     but laggier. Reset whenever a frame is invalid.
        """
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.backend = backend
        self.clahe = clahe
        self.smoothing = smoothing
        self.blink = BlinkDetector(threshold=blink_threshold, adaptive=adaptive_blink)
        self._detector = FaceMeshDetector() if backend == "mediapipe" else HaarDetector()
        self._smoothed: np.ndarray | None = None

    def process(self, frame: Frame) -> EyeFeatures:
        bgr, rgb, gray = prepare(frame.image, clahe=self.clahe)
        if self.backend == "mediapipe":
            features = self._process_mediapipe(frame, rgb)
        else:
            features = self._process_haar(frame, gray)
        features.backend = self.backend
        self._smooth(features)
        return features

    # MediaPipe backend

    def _process_mediapipe(self, frame: Frame, rgb: np.ndarray) -> EyeFeatures:
        mesh = self._detector.detect(rgb)
        if mesh is None or len(mesh.points) < L.NUM_LANDMARKS_WITH_IRIS:
            self.blink.update(None, frame.timestamp)
            return EyeFeatures(frame.frame_id, frame.timestamp, face_detected=False)

        pts = mesh.points
        rings = [pts[list(r)] for r in L.IRIS_RINGS]
        threshold = self.blink.threshold
        right = self._eye_from_mesh(pts, rings, L.RIGHT_EYE_EAR, L.RIGHT_EYE_CORNERS,
                                    L.RIGHT_EYE_LIDS, L.RIGHT_EYE_CONTOUR, threshold)
        left = self._eye_from_mesh(pts, rings, L.LEFT_EYE_EAR, L.LEFT_EYE_CORNERS,
                                   L.LEFT_EYE_LIDS, L.LEFT_EYE_CONTOUR, threshold)

        mean_ear = (left.ear + right.ear) / 2  # type: ignore[operator]
        blinking = self.blink.update(mean_ear, frame.timestamp)
        gaze = _mean_ratio(left.iris_ratio, right.iris_ratio)

        return EyeFeatures(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            face_detected=True,
            face_box=mesh.box,
            left=left,
            right=right,
            gaze_ratio=gaze,
            blink=blinking,
            head_pose=euler_from_matrix(mesh.transform) if mesh.transform is not None else None,
            confidence=_mesh_confidence(mesh, rgb.shape, left, right),
            valid=gaze is not None and not blinking,
            landmarks=pts,
        )

    @staticmethod
    def _eye_from_mesh(pts: np.ndarray, rings: list[np.ndarray], ear_idx, corner_idx,
                       lid_idx, contour_idx, threshold: float) -> EyeData:
        c1, c2 = pts[corner_idx[0]], pts[corner_idx[1]]
        corner_a, corner_b = (c1, c2) if c1[0] <= c2[0] else (c2, c1)  # image-left first
        eye_center = (c1 + c2) / 2
        # Assign whichever iris ring is closest to this eye.
        ring = min(rings, key=lambda r: np.linalg.norm(r[0] - eye_center))
        center, radius = iris_from_ring(ring)
        ear = eye_aspect_ratio(pts[list(ear_idx)])
        contour = pts[list(contour_idx)]
        return EyeData(
            eye_box=bounding_box(contour),
            iris_center=center,
            iris_radius=radius,
            iris_ratio=iris_ratio(np.array(center), corner_a, corner_b,
                                  pts[lid_idx[0]], pts[lid_idx[1]]),
            ear=ear,
            is_open=ear >= threshold,
            contour=contour,
        )

    # Haar baseline

    def _process_haar(self, frame: Frame, gray: np.ndarray) -> EyeFeatures:
        result = self._detector.detect(gray)
        if result is None:
            return EyeFeatures(frame.frame_id, frame.timestamp, face_detected=False)

        eyes: list[EyeData] = []
        for x, y, w, h in result.eye_boxes:
            # Haar eye boxes usually include the eyebrow, which is as dark as the
            # pupil - search only the lower 3/4 of the box.
            brow = h // 4
            pupil = pupil_by_threshold(gray[y + brow:y + h, x:x + w])
            center = (x + pupil[0], y + brow + pupil[1]) if pupil else None
            ratio = (pupil[0] / w, (brow + pupil[1]) / h) if pupil else None
            eyes.append(EyeData((x, y, w, h), center, None, ratio, ear=None, is_open=True))

        # In the raw camera image the subject's right eye appears on the image-left.
        right = eyes[0] if len(eyes) == 2 else None
        left = eyes[1] if len(eyes) == 2 else None
        if len(eyes) == 1:
            face_mid = result.face_box[0] + result.face_box[2] / 2
            if eyes[0].eye_box[0] + eyes[0].eye_box[2] / 2 < face_mid:
                right = eyes[0]
            else:
                left = eyes[0]

        gaze = _mean_ratio(left.iris_ratio if left else None, right.iris_ratio if right else None)
        return EyeFeatures(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            face_detected=True,
            face_box=result.face_box,
            left=left,
            right=right,
            gaze_ratio=gaze,
            blink=False,  # Haar can't measure eyelid closure
            confidence=0.5 * len(eyes),
            valid=gaze is not None and len(eyes) == 2,
        )

    def _smooth(self, f: EyeFeatures) -> None:
        if not f.valid or f.gaze_ratio is None:
            self._smoothed = None
            return
        g = np.array(f.gaze_ratio)
        if self._smoothed is not None and self.smoothing > 0:
            g = self.smoothing * self._smoothed + (1 - self.smoothing) * g
        self._smoothed = g
        f.gaze_ratio = (float(g[0]), float(g[1]))

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> EyeDetector:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _mean_ratio(a: Point | None, b: Point | None) -> Point | None:
    ratios = [r for r in (a, b) if r is not None]
    if not ratios:
        return None
    m = np.mean(ratios, axis=0)
    return float(m[0]), float(m[1])


def _mesh_confidence(mesh: FaceMesh, shape: tuple[int, ...], left: EyeData, right: EyeData) -> float:
    """Heuristic 0..1: landmarks inside the frame x eyes big enough to resolve the iris."""
    h, w = shape[:2]
    p = mesh.points
    inside = float(np.mean((p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)))
    eye_width = (left.eye_box[2] + right.eye_box[2]) / 2
    return inside * min(1.0, eye_width / 40.0)
