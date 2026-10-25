"""Debug overlay for demos and screenshots."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .schema import EyeData, EyeFeatures

GREEN = (80, 220, 80)
ORANGE = (40, 150, 255)
RED = (60, 60, 230)
WHITE = (240, 240, 240)
GREY = (140, 140, 140)
YELLOW = (40, 210, 240)


def draw_detections(img: np.ndarray, f: EyeFeatures, show_mesh: bool = False) -> None:
    """Geometry drawn in image space (call before any mirroring)."""
    if show_mesh and f.landmarks is not None:
        for x, y in f.landmarks[:468].astype(int):
            cv2.circle(img, (x, y), 1, GREY, -1, cv2.LINE_AA)
    if f.face_box:
        x, y, w, h = f.face_box
        cv2.rectangle(img, (x, y), (x + w, y + h), GREEN, 1, cv2.LINE_AA)
    for eye in (f.left, f.right):
        if eye is not None:
            _draw_eye(img, eye, f.blink)


def _draw_eye(img: np.ndarray, eye: EyeData, blink: bool) -> None:
    """Outline around the eye (orange while closed) and a small dot on the pupil."""
    colour = ORANGE if blink or not eye.is_open else GREEN
    if eye.contour is not None:
        cv2.polylines(img, [eye.contour.astype(np.int32)], True, colour, 1, cv2.LINE_AA)
    else:  # Haar backend has no landmarks, only a box
        x, y, w, h = eye.eye_box
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, 1, cv2.LINE_AA)
    if eye.iris_center is not None and not blink:
        c = (int(eye.iris_center[0]), int(eye.iris_center[1]))
        cv2.circle(img, c, 2, GREEN, -1, cv2.LINE_AA)


def draw_hud(img: np.ndarray, f: EyeFeatures, fps: float, blink_count: int,
             threshold: float, recording: bool, ear_history: Sequence[float]) -> None:
    """Text, gaze-ratio panel and EAR graph (drawn after mirroring so text reads correctly)."""
    lines = [
        f"backend: {f.backend}   fps: {fps:4.1f}",
        f"face: {'yes' if f.face_detected else 'NO'}   valid: {f.valid}   conf: {f.confidence:.2f}",
    ]
    if f.left and f.right and f.left.ear is not None and f.right.ear is not None:
        lines.append(f"EAR L {f.left.ear:.3f}  R {f.right.ear:.3f}  thr {threshold:.3f}")
    if f.gaze_ratio:
        lines.append(f"gaze ratio x {f.gaze_ratio[0]:.3f}  y {f.gaze_ratio[1]:.3f}")
    if f.left and f.right and f.left.iris_center and f.right.iris_center:
        (lx, ly), (rx, ry) = f.left.iris_center, f.right.iris_center
        lines.append(f"iris px  L ({lx:.0f}, {ly:.0f})  R ({rx:.0f}, {ry:.0f})")
    if f.head_pose:
        yaw, pitch, roll = f.head_pose
        lines.append(f"head yaw {yaw:+5.1f}  pitch {pitch:+5.1f}  roll {roll:+5.1f}")
    lines.append(f"blinks: {blink_count}")

    pad, lh = 10, 22
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (430, pad + lh * len(lines) + 4), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (pad, pad + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, WHITE, 1, cv2.LINE_AA)

    if f.blink:
        cv2.putText(img, "BLINK", (img.shape[1] // 2 - 60, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, RED, 3, cv2.LINE_AA)
    if recording:
        cv2.circle(img, (img.shape[1] - 30, 30), 10, RED, -1)
        cv2.putText(img, "REC", (img.shape[1] - 85, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)

    _draw_gaze_panel(img, f)
    _draw_ear_graph(img, ear_history, threshold)


def _draw_gaze_panel(img: np.ndarray, f: EyeFeatures) -> None:
    """Where the iris sits inside the eye - the raw signal Team 3 calibrates."""
    w, h = 180, 110
    x0, y0 = img.shape[1] - w - 15, 60
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (30, 30, 30), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), GREY, 1)
    cv2.line(img, (x0 + w // 2, y0), (x0 + w // 2, y0 + h), (70, 70, 70), 1)
    cv2.line(img, (x0, y0 + h // 2), (x0 + w, y0 + h // 2), (70, 70, 70), 1)
    cv2.putText(img, "iris ratio", (x0 + 4, y0 + h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)
    if f.gaze_ratio and f.valid:
        gx = float(np.clip(f.gaze_ratio[0], 0, 1))
        gy = float(np.clip(f.gaze_ratio[1], 0, 1))
        cv2.circle(img, (int(x0 + gx * w), int(y0 + gy * h)), 7, YELLOW, -1, cv2.LINE_AA)


def _draw_ear_graph(img: np.ndarray, history: Sequence[float], threshold: float) -> None:
    if len(history) < 2:
        return
    h_img, w_img = img.shape[:2]
    gh, top = 80, h_img - 90
    scale = gh / 0.45  # EAR range shown: 0 .. 0.45

    overlay = img.copy()
    cv2.rectangle(overlay, (0, top - 5), (w_img, h_img), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

    ty = int(top + gh - threshold * scale)
    cv2.line(img, (0, ty), (w_img, ty), RED, 1)
    step = w_img / max(len(history) - 1, 1)
    pts = np.array([(int(i * step), int(top + gh - min(e, 0.45) * scale))
                    for i, e in enumerate(history)], np.int32)
    cv2.polylines(img, [pts], False, GREEN, 2, cv2.LINE_AA)
    cv2.putText(img, "EAR", (8, top + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
