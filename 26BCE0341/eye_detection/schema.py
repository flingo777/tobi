"""Shared data contract between the modules of Batch 1.

Frame        : produced by Team 1 (input acquisition), consumed by this module.
EyeFeatures  : produced by this module, consumed by Team 3 (calibration)
               and logged to CSV for Team 5 (dataset & evaluation).

Conventions
-----------
* timestamp  : seconds since the Unix epoch (time.time()), assigned by Team 1.
               Every module keeps this value so rows can be joined later.
* left/right : the *subject's* own left/right eye, not the image side.
* pixels     : coordinates in the raw (un-mirrored) camera image.
* ratios     : 0..1 position of the iris inside the eye, measured in the raw
               camera image. x: 0 = image-left corner, 1 = image-right corner.
               y: 0 = upper eyelid, 1 = lower eyelid. (0.5, 0.5) ~ centred.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Box = tuple[int, int, int, int]  # x, y, w, h
Point = tuple[float, float]


@dataclass
class Frame:
    image: np.ndarray  # BGR, as returned by cv2.VideoCapture
    timestamp: float
    frame_id: int


@dataclass
class EyeData:
    eye_box: Box
    iris_center: Point | None
    iris_radius: float | None
    iris_ratio: Point | None
    ear: float | None  # Eye Aspect Ratio; None when the backend can't compute it
    is_open: bool
    contour: np.ndarray | None = field(default=None, repr=False)  # for drawing only


@dataclass
class EyeFeatures:
    frame_id: int
    timestamp: float
    face_detected: bool
    face_box: Box | None = None
    left: EyeData | None = None
    right: EyeData | None = None
    gaze_ratio: Point | None = None  # mean of both iris ratios -> Team 3 input
    blink: bool = False  # -> Team 5 "Blink" column
    head_pose: tuple[float, float, float] | None = None  # yaw, pitch, roll (degrees)
    confidence: float = 0.0  # heuristic quality score 0..1, see pipeline.py
    valid: bool = False  # True only when gaze_ratio is safe to use
    backend: str = ""
    landmarks: np.ndarray | None = field(default=None, repr=False)  # for drawing only

    def to_row(self, user_id: str = "") -> dict[str, object]:
        """Flatten into one CSV row (see CSV_COLUMNS)."""

        def r(v: float | None) -> object:
            return "" if v is None else round(float(v), 4)

        def pair(p: Point | None) -> tuple[object, object]:
            return ("", "") if p is None else (r(p[0]), r(p[1]))

        lr = self.left.iris_ratio if self.left else None
        rr = self.right.iris_ratio if self.right else None
        yaw, pitch, roll = self.head_pose if self.head_pose else (None, None, None)
        gx, gy = pair(self.gaze_ratio)
        lx, ly = pair(lr)
        lpx, lpy = pair(self.left.iris_center if self.left else None)
        rpx, rpy = pair(self.right.iris_center if self.right else None)
        rx, ry = pair(rr)
        return {
            "user_id": user_id,
            "timestamp": f"{self.timestamp:.3f}",
            "frame_id": self.frame_id,
            "backend": self.backend,
            "face_detected": self.face_detected,
            "valid": self.valid,
            "gaze_ratio_x": gx,
            "gaze_ratio_y": gy,
            "left_iris_x": lx,
            "left_iris_y": ly,
            "right_iris_x": rx,
            "right_iris_y": ry,
            "left_iris_px": lpx,  # iris centre in image pixels
            "left_iris_py": lpy,
            "right_iris_px": rpx,
            "right_iris_py": rpy,
            "ear_left": r(self.left.ear) if self.left else "",
            "ear_right": r(self.right.ear) if self.right else "",
            "blink": self.blink,
            "yaw": r(yaw),
            "pitch": r(pitch),
            "roll": r(roll),
            "confidence": r(self.confidence),
        }


CSV_COLUMNS = list(EyeFeatures(frame_id=0, timestamp=0.0, face_detected=False).to_row())
