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

Bad readings are dropped instead of averaged in: an eye whose lids are nearly shut, or
whose iris landmarks land outside it, is not used that frame. The two eyes are then
combined with the more open eye counting for more, and when the eyes disagree (glare on
glasses, one eye turned in, a bad landmark) the more open one is used on its own, since
averaging a good reading with a bad one moves the cursor by half the error. A median
over the last few frames removes what jitter is left, and restarts when the eyes jump,
so the smoothing costs no lag on a saccade.

A blink is both eyes' EAR below 70 % of their own open-eye level for 2+ frames. Each eye
is compared with itself, so a narrow eye, ptosis or one badly fitting lens does not lift
or sink the threshold for the other eye.
"""

from __future__ import annotations

import math
import time
from typing import NamedTuple, Sequence

import numpy as np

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

MIN_OPEN = 0.12           # lid gap / eye width below this: the iris is half hidden, so don't read it
IRIS_MARGIN = 0.35        # an iris centre further than this outside the eye's corners is a bad landmark fit
IRIS_Y_LIMIT = 0.5        # ... and so is one this far off the corner line, in eye widths
EYE_DISAGREEMENT = 0.12   # both eyes see the same gaze; further apart than this, one of them is wrong
SACCADE = 0.06            # an iris jump this large (eye widths) is a new fixation, not jitter


class EyeReading(NamedTuple):
    """One eye, in its own rotated frame (unpacks as x, y, open)."""

    x: float     # iris centre along the corner-to-corner line: 0 = one corner, 1 = the other
    y: float     # iris centre off that line, in eye widths (+ = down the face)
    open: float  # lid gap / eye width


def eye_aspect_ratio(p: np.ndarray) -> float:
    """(|p2-p6| + |p3-p5|) / (2 |p1-p4|): ~0.3 open, towards 0 closed."""
    horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
    if horizontal < 1e-6:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / horizontal)


def eye_features(p: np.ndarray, eye: dict) -> EyeReading | None:
    """Iris position and lid gap for one eye, in the eye's own rotated frame.

    None when the reading can't be trusted: a degenerate eye, lids too close together for
    the iris to be visible (the landmark then sits anywhere), or an iris centre that landed
    outside the eye. Those frames used to be averaged in and dragged the cursor with them.
    """
    a, b = p[eye["corners"][0]], p[eye["corners"][1]]
    if a[0] > b[0]:
        a, b = b, a
    width = float(np.linalg.norm(b - a))
    if width < 1e-6:
        return None
    u = (b - a) / width
    n = np.array([-u[1], u[0]])  # perpendicular, pointing down the face
    iris = p[list(eye["iris"])].mean(axis=0)
    along = float(np.dot(iris - a, u) / width)
    below = float(np.dot(iris - (a + b) / 2, n) / width)
    opening = float(np.linalg.norm(p[eye["lids"][0]] - p[eye["lids"][1]]) / width)
    if opening < MIN_OPEN or abs(below) > IRIS_Y_LIMIT or not -IRIS_MARGIN <= along <= 1 + IRIS_MARGIN:
        return None
    return EyeReading(along, below, opening)


def fuse_eyes(readings: Sequence[EyeReading]) -> tuple[float, float, float, float]:
    """Combine the eyes into one gaze reading: (iris_x, iris_y, open, eye disagreement).

    The more open eye counts for more, and two eyes that disagree strongly are not
    averaged: the more open one is used alone, because averaging a good reading with a bad
    one halves the error instead of cancelling it. A missing or rejected eye simply leaves
    the other one.
    """
    if len(readings) == 1:
        r = readings[0]
        return r.x, r.y, r.open, 0.0
    first, second = readings
    spread = float(max(abs(first.x - second.x), abs(first.y - second.y)))
    if spread > EYE_DISAGREEMENT:
        r = first if first.open >= second.open else second
        return r.x, r.y, r.open, spread
    w1, w2 = max(first.open, 0.02), max(second.open, 0.02)
    total = w1 + w2
    return ((w1 * first.x + w2 * second.x) / total,
            (w1 * first.y + w2 * second.y) / total,
            (first.open + second.open) / 2,  # openness is a gaze cue, not an eye-selection weight
            spread)


class FeatureSmoother:
    """Median of the last few readings, restarted when the eyes jump.

    A running median removes the landmark jitter, but after a saccade it still holds the
    old frames for half its length, which is felt as lag on every look at a button. Clearing
    the buffer when the iris jumps by more than a saccade keeps the smoothing while the eyes
    are still and costs nothing when they move.
    """

    def __init__(self, frames: int = 5, jump: float = SACCADE):
        self.frames, self.jump = frames, jump
        self._buffer: list[np.ndarray] = []

    def reset(self) -> None:
        self._buffer.clear()

    def push(self, features) -> tuple[float, ...]:
        f = np.asarray(features, float)
        if self._buffer and float(np.max(np.abs(f[:3] - np.median(self._buffer, axis=0)[:3]))) > self.jump:
            self._buffer.clear()
        self._buffer.append(f)
        del self._buffer[:-self.frames]
        return tuple(float(v) for v in np.median(self._buffer, axis=0))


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
    """Blink = the eyes' EAR below `close_ratio` of their own open-eye level, for 2+ frames.

    The reference is each eye's open-eye EAR (80th percentile of the last few seconds of
    open frames), so the threshold follows the user instead of a fixed 0.12-0.25 window that
    was too strict for wide-eyed users and too loose for narrow-eyed ones. Until there is
    enough history the fixed `threshold` applies.
    """

    def __init__(self, threshold: float = 0.18, min_frames: int = 2, window: int = 300,
                 close_ratio: float = 0.7):
        self.default = threshold
        self.min_frames = min_frames
        self.close_ratio = close_ratio
        self._history: list[np.ndarray] = []
        self._window = window
        self._closed = 0
        self.count = 0

    def _baseline(self) -> np.ndarray | None:
        if len(self._history) < 30:
            return None
        return np.percentile(np.asarray(self._history), 80, axis=0)

    @property
    def threshold(self) -> float:
        """The EAR the eyes currently have to fall below (mean over the eyes), for logs and the UI."""
        base = self._baseline()
        return float(self.close_ratio * base.mean()) if base is not None else self.default

    def update(self, ears: float | Sequence[float] | None) -> bool:
        """Feed one frame's EAR (one value, or one per eye). True while the eyes count as closed."""
        if ears is None:
            self._closed = 0
            return False
        values = np.atleast_1d(np.asarray(ears, float))
        if not values.size or not np.all(np.isfinite(values)):
            self._closed = 0
            return False
        base = self._baseline()
        if base is not None and base.shape != values.shape:  # scalar frames mixed with per-eye frames
            self._history.clear()
            base = None
        # Per-eye ratios, averaged: one eye whose lids don't follow (glare, an odd angle) still
        # leaves the blink visible, and an eye that is simply narrower no longer masks it.
        closed = bool(np.mean(values / np.maximum(base, 1e-6)) < self.close_ratio) if base is not None \
            else bool(values.mean() < self.default)
        if closed:
            self._closed += 1
        else:
            if self._closed >= self.min_frames:
                self.count += 1
            self._closed = 0
            self._history.append(values)
            del self._history[:-self._window]
        return self._closed >= self.min_frames


class EyeTracker:
    def __init__(self, model_path=MODEL_PATH):
        # Imported here so the geometry, fusion and blink logic can be used (and tested)
        # without MediaPipe, which only a live camera needs.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1
        self.blink = BlinkDetector()
        self.smoother = FeatureSmoother()

    def process(self, rgb: np.ndarray) -> dict:
        """Analyse one RGB frame. Returns a dict: face, blink, valid, features, raw, points."""
        ms = max(int(time.monotonic() * 1000), self._last_ms + 1)  # VIDEO mode needs rising timestamps
        self._last_ms = ms
        result = self._landmarker.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ms)
        if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
            self.blink.update(None)
            self.smoother.reset()
            return {"face": False, "blink": False, "valid": False, "features": None, "raw": {}, "points": None}

        h, w = rgb.shape[:2]
        p = np.array([(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]])
        ears = [eye_aspect_ratio(p[list(e["ear"])]) for e in EYES]
        blinking = self.blink.update(ears)
        readings = [r for r in (eye_features(p, e) for e in EYES) if r is not None]

        matrices = result.facial_transformation_matrixes
        yaw, pitch, roll = head_angles(matrices[0]) if matrices else (0.0, 0.0, 0.0)
        centres = [(p[e["corners"][0]] + p[e["corners"][1]]) / 2 for e in EYES]
        face_x, face_y = (centres[0] + centres[1]) / 2 / np.array([w, h])
        face_scale = float(np.linalg.norm(centres[0] - centres[1]) / w)

        raw = {"ear": round(float(np.mean(ears)), 4), "yaw": round(yaw, 2), "pitch": round(pitch, 2),
               "roll": round(roll, 2), "face_x": round(float(face_x), 4), "face_y": round(float(face_y), 4),
               "face_scale": round(face_scale, 4), "eyes": len(readings)}
        out = {"face": True, "blink": blinking, "valid": False, "features": None, "raw": raw, "points": p}
        if not readings or blinking:
            return out
        ix, iy, op, spread = fuse_eyes(readings)
        raw["eye_spread"] = round(spread, 4)
        features = self.smoother.push((ix, iy, op, yaw, pitch, float(face_x), float(face_y), face_scale))
        raw.update(iris_x=round(float(features[0]), 4), iris_y=round(float(features[1]), 4),
                   open=round(float(features[2]), 4))
        out["valid"] = True
        out["features"] = features
        return out

    def close(self) -> None:
        self._landmarker.close()
