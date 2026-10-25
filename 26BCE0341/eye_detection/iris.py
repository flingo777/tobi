"""[D]+[E] Eye region, iris/pupil localisation and normalised iris position."""

from __future__ import annotations

import cv2
import numpy as np

from .schema import Box, Point


def bounding_box(points: np.ndarray, pad: float = 0.25) -> Box:
    """Axis-aligned box around points, padded by a fraction of its size."""
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return int(x0 - px), int(y0 - py), int(x1 - x0 + 2 * px), int(y1 - y0 + 2 * py)


def iris_from_ring(ring: np.ndarray) -> tuple[Point, float]:
    """ring[0] is the iris centre, ring[1:] lie on its edge."""
    center = ring[0]
    radius = float(np.linalg.norm(ring[1:] - center, axis=1).mean())
    return (float(center[0]), float(center[1])), radius


def iris_ratio(iris: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray,
               lid_top: np.ndarray, lid_bottom: np.ndarray) -> Point | None:
    """Position of the iris inside the eye, in the eye's own (rotated) frame.

    x: projection onto the corner-to-corner axis, 0 at corner_a, 1 at corner_b.
    y: projection onto the perpendicular, 0 at upper lid, 1 at lower lid.
    Working in the eye's frame makes the ratio robust to head roll, face
    distance and where the face is in the image.
    """
    axis = corner_b - corner_a
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    u = axis / length
    n = np.array([-u[1], u[0]])  # perpendicular, points "down" when u points right

    rx = float(np.dot(iris - corner_a, u) / length)
    top = float(np.dot(lid_top - corner_a, n))
    bottom = float(np.dot(lid_bottom - corner_a, n))
    if bottom - top < 0.05 * length:  # lids (almost) touching - eye closed
        return None
    ry = float((np.dot(iris - corner_a, n) - top) / (bottom - top))
    return rx, ry


def pupil_by_threshold(eye_gray: np.ndarray) -> Point | None:
    """Classical pupil localisation: centroid of the darkest blob in an eye crop.

    Used by the Haar baseline, where no iris landmarks are available.
    Returns coordinates relative to the crop.
    """
    if eye_gray.size == 0:
        return None
    blurred = cv2.GaussianBlur(eye_gray, (7, 7), 0)
    # The pupil/iris is roughly the darkest ~12% of the eye region; when it is
    # smaller than that, fall back to a level between the darkest and median value.
    darkest, median = float(blurred.min()), float(np.median(blurred))
    level = min(float(np.percentile(blurred, 12)), darkest + 0.5 * (median - darkest))
    _, mask = cv2.threshold(blurred, level, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    m = cv2.moments(max(contours, key=cv2.contourArea))
    if m["m00"] == 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]
