"""End-to-end checks of EyeDetector.process() on synthetic frames."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eye_detection import EyeDetector, Frame  # noqa: E402


@pytest.mark.parametrize("backend", ["mediapipe", "haar"])
def test_no_face_gives_invalid_row(backend):
    with EyeDetector(backend=backend) as det:
        blank = np.full((480, 640, 3), 127, np.uint8)
        f = det.process(Frame(blank, timestamp=1.0, frame_id=1))
    assert f.face_detected is False
    assert f.valid is False
    assert f.gaze_ratio is None
    assert f.frame_id == 1 and f.timestamp == 1.0


def test_face_image(tmp_path):
    """Runs only if tests/data/face.jpg exists (any frontal face photo)."""
    import cv2

    path = Path(__file__).parent / "data" / "face.jpg"
    if not path.exists():
        pytest.skip("add tests/data/face.jpg to run this test")
    img = cv2.imread(str(path))
    with EyeDetector() as det:
        f = det.process(Frame(img, 1.0, 1))
    assert f.face_detected and f.valid
    assert 0.2 < f.gaze_ratio[0] < 0.8
    assert f.left.ear > 0.15 and f.right.ear > 0.15
