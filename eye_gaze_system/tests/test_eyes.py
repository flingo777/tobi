"""Team 2's geometry, two-eye fusion, smoothing and blink logic, on synthetic landmarks."""

import math
import types

import numpy as np
import pytest

from gaze import eyes


def landmark_array() -> np.ndarray:
    return np.zeros((478, 2), dtype=float)


def test_eye_aspect_ratio_open_eye():
    # p1/p4 horizontal corners, p2/p6 and p3/p5 vertical lid pairs
    pts = np.array([[0, 0], [25, 10], [75, 10], [100, 0], [75, -10], [25, -10]], float)
    assert eyes.eye_aspect_ratio(pts) == pytest.approx(0.2)


def test_eye_aspect_ratio_closed_or_degenerate():
    assert eyes.eye_aspect_ratio(np.zeros((6, 2))) == 0.0
    closed = np.array([[0, 0], [25, 0], [75, 0], [100, 0], [75, 0], [25, 0]], float)
    assert eyes.eye_aspect_ratio(closed) == pytest.approx(0.0)


def test_eye_features_in_the_eyes_own_frame():
    p = landmark_array()
    p[33], p[133] = (0, 0), (100, 0)          # eye corners
    p[list(eyes.EYES[0]["iris"])] = (50, 10)  # iris centre: halfway across, below the corner line
    p[159], p[145] = (50, 5), (50, 45)        # lids: 40 px apart
    f = eyes.eye_features(p, eyes.EYES[0])
    assert (f.x, f.y, f.open) == pytest.approx((0.5, 0.1, 0.4))
    assert tuple(f) == pytest.approx((0.5, 0.1, 0.4))  # still unpacks as (x, y, open)


def test_eye_features_is_none_for_a_degenerate_eye():
    assert eyes.eye_features(landmark_array(), eyes.EYES[0]) is None


def test_eye_features_rejects_a_nearly_closed_eye():
    """With the lids nearly shut the iris landmarks sit anywhere; that frame must not be used."""
    p = landmark_array()
    p[33], p[133] = (0, 0), (100, 0)
    p[list(eyes.EYES[0]["iris"])] = (50, 2)
    p[159], p[145] = (50, 4), (50, 8)         # 4 px apart: 4 % of the eye width
    assert eyes.eye_features(p, eyes.EYES[0]) is None


def test_eye_features_rejects_iris_landmarks_outside_the_eye():
    p = landmark_array()
    p[33], p[133] = (0, 0), (100, 0)
    p[list(eyes.EYES[0]["iris"])] = (250, 0)  # iris centre 2.5 eye widths past the corner
    p[159], p[145] = (50, 5), (50, 45)
    assert eyes.eye_features(p, eyes.EYES[0]) is None


def test_fuse_eyes_weights_and_flags_disagreement():
    both = [eyes.EyeReading(0.45, 0.02, 0.30), eyes.EyeReading(0.50, 0.03, 0.36)]
    x, y, op, spread = eyes.fuse_eyes(both)
    assert 0.45 < x < 0.50 and 0.02 < y < 0.03       # weighted towards the wider eye
    assert op == pytest.approx(0.33) and spread == pytest.approx(0.05, abs=1e-6)
    # One eye wrong (glare, turned eye): use the wider eye alone instead of the average
    wrong = [eyes.EyeReading(0.42, 0.02, 0.34), eyes.EyeReading(0.78, 0.03, 0.25)]
    x, _, op, spread = eyes.fuse_eyes(wrong)
    assert x == pytest.approx(0.42) and op == pytest.approx(0.34) and spread == pytest.approx(0.36)
    # A single usable eye is used as it is
    assert eyes.fuse_eyes([eyes.EyeReading(0.6, -0.02, 0.3)]) == (0.6, -0.02, 0.3, 0.0)


def test_feature_smoother_removes_jitter_while_the_eyes_are_still():
    rng = np.random.default_rng(0)
    sm, pushed, out = eyes.FeatureSmoother(), [], []
    for _ in range(40):
        v = 0.5 + rng.normal(0, 0.004)
        pushed.append(v)
        out.append(sm.push((v, 0.01, 0.35, 0.0, 5.0, 0.5, 0.45, 0.08))[0])
    assert np.std(out[10:]) < 0.6 * np.std(pushed[10:])  # jitter is halved or better
    assert float(np.mean(out[10:])) == pytest.approx(0.5, abs=0.003)


def test_feature_smoother_keeps_small_moves_inside_the_median():
    """A slow drift is not a saccade: it stays inside the median window instead of resetting it."""
    sm = eyes.FeatureSmoother()
    for _ in range(5):
        sm.push((0.50, 0.0, 0.35, 0.0, 5.0, 0.5, 0.45, 0.08))
    assert sm.push((0.53, 0.0, 0.35, 0.0, 5.0, 0.5, 0.45, 0.08))[0] == pytest.approx(0.50)


def test_feature_smoother_restarts_on_a_saccade():
    sm = eyes.FeatureSmoother()
    for _ in range(5):
        sm.push((0.35, 0.0, 0.35, 0.0, 5.0, 0.5, 0.45, 0.08))
    assert sm.push((0.55, 0.0, 0.35, 0.0, 5.0, 0.5, 0.45, 0.08))[0] == pytest.approx(0.55)
    # ... and the next frame is not dragged halfway back to the old fixation
    assert sm.push((0.56, 0.0, 0.35, 0.0, 5.0, 0.5, 0.45, 0.08))[0] > 0.55


def open_face(w: int = 1280, h: int = 720) -> np.ndarray:
    """478 landmarks, in pixels, of a face with both eyes open and the iris centred in each eye."""
    p = landmark_array()
    geometry = [  # corners, lids, iris centre -- the same shape for both eyes
        ((0, 200), (100, 200), (50, 205), (50, 245), (50, 210)),
        ((400, 200), (500, 200), (450, 205), (450, 245), (450, 210)),
    ]
    for eye, (a, b, top, bottom, iris) in zip(eyes.EYES, geometry):
        p[eye["corners"][0]], p[eye["corners"][1]] = a, b
        p[eye["lids"][0]], p[eye["lids"][1]] = top, bottom
        p[list(eye["iris"])] = iris
        # EAR points: p1/p4 are the corners themselves, p2/p3 and p6/p5 the lid pairs
        for i, (dx, dy) in zip(eye["ear"], ((0, 0), (25, 10), (75, 10), (100, 0), (75, -10), (25, -10))):
            p[i] = (a[0] + dx, a[1] + dy)
    return p


class _FakeLandmarker:
    """Stands in for MediaPipe so the whole process() path can be checked without a camera."""

    def __init__(self, points: np.ndarray, w: int, h: int):
        self.points, self.w, self.h = points, w, h

    def detect_for_video(self, image, ms):
        marks = [types.SimpleNamespace(x=x / self.w, y=y / self.h) for x, y in self.points]
        return types.SimpleNamespace(face_landmarks=[marks], facial_transformation_matrixes=[np.eye(4)])

    def close(self) -> None:
        pass


def fake_tracker(points: np.ndarray, w: int = 1280, h: int = 720) -> eyes.EyeTracker:
    tracker = object.__new__(eyes.EyeTracker)  # skip __init__: that is what loads MediaPipe
    tracker._mp = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="srgb"))
    tracker._landmarker = _FakeLandmarker(points, w, h)
    tracker._last_ms = -1
    tracker.blink = eyes.BlinkDetector()
    tracker.smoother = eyes.FeatureSmoother()
    return tracker


def test_process_turns_synthetic_landmarks_into_one_gaze_feature_vector():
    r = fake_tracker(open_face()).process(np.zeros((720, 1280, 3), np.uint8))
    assert r["face"] is True and r["blink"] is False and r["valid"] is True
    ix, iy, op, yaw, pitch, face_x, face_y, face_scale = r["features"]
    assert (ix, iy, op) == pytest.approx((0.5, 0.1, 0.4), abs=1e-6)  # halfway across, below the corner line
    assert r["raw"]["eyes"] == 2 and r["raw"]["eye_spread"] == pytest.approx(0.0)
    assert r["raw"]["iris_x"] == pytest.approx(0.5, abs=1e-4)  # what calibration reads
    assert face_scale == pytest.approx(400 / 1280, abs=1e-6)   # eye distance / image width


def test_process_uses_the_open_eye_when_the_other_one_is_unusable():
    p = open_face()
    p[list(eyes.EYES[1]["iris"])] = (450, 199)   # 19 px below the corner line
    p[386], p[374] = (450, 199.5), (450, 200.5)  # ... and its lids almost shut: no reading
    r = fake_tracker(p).process(np.zeros((720, 1280, 3), np.uint8))
    assert r["valid"] is True and r["raw"]["eyes"] == 1
    assert r["features"][0] == pytest.approx(0.5, abs=1e-6)  # the open eye, not the mean
    assert r["raw"]["eye_spread"] == 0.0  # only one reading: nothing to disagree with


def test_head_angles_of_identity_are_zero():
    assert eyes.head_angles(np.eye(4)) == pytest.approx((0.0, 0.0, 0.0))


@pytest.mark.parametrize("degrees", [20.0, -20.0])
def test_head_angles_recover_yaw(degrees):
    angle = math.radians(degrees)
    r = np.eye(4)
    r[0, 0], r[0, 2], r[2, 0], r[2, 2] = math.cos(angle), math.sin(angle), -math.sin(angle), math.cos(angle)
    yaw, pitch, roll = eyes.head_angles(r)
    assert yaw == pytest.approx(degrees, abs=1e-6)
    assert pitch == pytest.approx(0.0, abs=1e-6) and roll == pytest.approx(0.0, abs=1e-6)


def test_blink_detector_counts_a_blink_after_min_frames():
    det = eyes.BlinkDetector(threshold=0.2, min_frames=2)
    for _ in range(30):
        det.update(0.3)  # build the open-eye history so the threshold adapts
    assert det.update(0.05) is False  # one closed frame is not a blink yet
    assert det.update(0.05) is True
    assert det.update(0.3) is False  # eyes reopened: the blink is counted once
    assert det.count == 1


def test_blink_detector_ignores_missing_eyes():
    det = eyes.BlinkDetector(threshold=0.2, min_frames=1)
    assert det.update(0.1) is True
    assert det.update(None) is False  # no face resets the closed streak
    assert det.count == 0


def test_blink_threshold_follows_the_users_own_ear():
    """The cut-off is a fraction of this user's open-eye EAR, not a fixed 0.12-0.25 window."""
    det = eyes.BlinkDetector(min_frames=1)
    for _ in range(40):
        det.update(0.45)                  # wide-open eyes: the old threshold was clipped to 0.25
    assert det.threshold == pytest.approx(0.7 * 0.45)
    assert det.update(0.30) is True       # a partial blink this user makes is seen
    assert det.update(0.45) is False
    assert det.count == 1


def test_blink_compares_each_eye_with_its_own_open_level():
    """One narrow eye (ptosis) no longer sets the cut-off for the wide one."""
    det = eyes.BlinkDetector(min_frames=1)
    for _ in range(40):
        det.update((0.50, 0.18))
    assert det.update((0.325, 0.117)) is True   # both eyes at 65 % of their own openness


def test_blink_is_counted_when_one_eyes_lids_do_not_follow():
    """Glare or an odd angle can leave one eye reading open while the other closes."""
    det = eyes.BlinkDetector(min_frames=2)
    for _ in range(40):
        det.update((0.34, 0.34))
    assert det.update((0.34, 0.03)) is False
    assert det.update((0.34, 0.03)) is True
    assert det.update((0.34, 0.34)) is False
    assert det.count == 1
