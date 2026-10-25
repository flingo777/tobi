import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eye_detection.blink import BlinkDetector, eye_aspect_ratio  # noqa: E402
from eye_detection.head_pose import euler_from_matrix  # noqa: E402
from eye_detection.iris import iris_ratio, pupil_by_threshold  # noqa: E402
from eye_detection.schema import CSV_COLUMNS, EyeFeatures  # noqa: E402


def eye_points(opening: float) -> np.ndarray:
    """Synthetic p1..p6 for a 30 px wide eye with the given lid opening (px)."""
    h = opening / 2
    return np.array([[0, 0], [10, -h], [20, -h], [30, 0], [20, h], [10, h]], float)


def test_ear_open_vs_closed():
    assert eye_aspect_ratio(eye_points(10)) == pytest.approx(10 / 30)
    assert eye_aspect_ratio(eye_points(0)) == 0.0


def test_blink_needs_consecutive_frames():
    b = BlinkDetector(threshold=0.2, min_frames=2)
    assert not b.update(0.3, 0.00)
    assert not b.update(0.1, 0.03)  # 1 closed frame: not yet a blink
    assert b.update(0.1, 0.06)  # 2nd closed frame: blink
    assert not b.update(0.3, 0.09)
    assert b.blink_count == 1
    assert b.last_blink_duration == pytest.approx(0.06)


def test_single_noisy_frame_is_not_a_blink():
    b = BlinkDetector(threshold=0.2, min_frames=2)
    for ear in (0.3, 0.1, 0.3, 0.3):
        b.update(ear, 0)
    assert b.blink_count == 0


def test_adaptive_threshold_follows_user():
    b = BlinkDetector(adaptive=True, ratio=0.75)
    for _ in range(60):
        b.update(0.24, 0)  # a user with narrow eyes
    assert b.threshold == pytest.approx(0.18)


@pytest.mark.parametrize("angle", [0, 20, -35])
def test_iris_ratio_is_rotation_invariant(angle):
    a = np.radians(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def p(x, y):
        return rot @ np.array([x, y], float) + 100

    rx, ry = iris_ratio(p(7.5, 2.5), p(0, 0), p(30, 0), p(15, -5), p(15, 5))
    assert rx == pytest.approx(0.25)
    assert ry == pytest.approx(0.75)


def test_iris_ratio_none_when_eye_closed():
    assert iris_ratio(np.array([15, 0.]), np.array([0, 0.]), np.array([30, 0.]),
                      np.array([15, -0.2]), np.array([15, 0.2])) is None


def test_pupil_threshold_finds_dark_blob():
    eye = np.full((40, 60), 200, np.uint8)
    yy, xx = np.mgrid[:40, :60]
    eye[(xx - 42) ** 2 + (yy - 18) ** 2 < 36] = 20
    cx, cy = pupil_by_threshold(eye)
    assert cx == pytest.approx(42, abs=1.5)
    assert cy == pytest.approx(18, abs=1.5)


def test_head_pose_identity_is_zero():
    assert euler_from_matrix(np.eye(4)) == pytest.approx((0, 0, 0))


def test_csv_row_for_missing_face():
    row = EyeFeatures(frame_id=3, timestamp=12.5, face_detected=False).to_row("U01")
    assert list(row) == CSV_COLUMNS
    assert row["valid"] is False and row["gaze_ratio_x"] == ""
