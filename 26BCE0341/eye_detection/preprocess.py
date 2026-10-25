"""[A] Frame preprocessing."""

import cv2
import numpy as np

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance_contrast(bgr: np.ndarray) -> np.ndarray:
    """CLAHE on the luminance channel - helps in dim or uneven lighting."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((_clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def prepare(bgr: np.ndarray, clahe: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bgr, rgb, gray) versions of the frame."""
    if clahe:
        bgr = enhance_contrast(bgr)
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return bgr, rgb, gray
