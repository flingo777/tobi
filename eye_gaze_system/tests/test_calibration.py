"""Calibration model, accuracy measurement and profiles, on synthetic eyes."""

import numpy as np
import pytest

from gaze import calibration as cal
from gaze.sources import OneEuroFilter

W, H = 1600, 900
rng = np.random.default_rng(0)


def eye_features(x, y, n=30, yaw=0.0, noise=0.004):
    """Fake features for looking at (x, y), in config.FEATURES order:
    iris moves with horizontal gaze (and against head yaw), eye openness with vertical gaze."""
    ix = 0.35 + 0.3 * x / W - 0.01 * yaw + rng.normal(0, noise, n)
    iy = 0.02 + 0.03 * y / H + rng.normal(0, noise, n)
    op = 0.36 - 0.08 * y / H + rng.normal(0, noise, n)
    yaws = yaw + rng.normal(0, 0.5, n)
    pitch = rng.normal(5, 0.5, n)
    face = np.tile([0.5, 0.45, 0.08], (n, 1)) + rng.normal(0, 0.002, (n, 3))
    return np.column_stack([ix, iy, op, yaws, pitch, face])


def collect(points, **kw):
    return [(p, eye_features(*p, **kw)) for p in points]


def test_points_layout():
    assert len(cal.target_points(9, W, H)) == 9 and len(cal.target_points(5, W, H)) == 5
    assert cal.target_points(5, W, H)[2] == (W // 2, H // 2)
    with pytest.raises(ValueError):
        cal.target_points(7, W, H)


def test_fit_and_validate_on_unseen_points():
    model, loo = cal.fit_calibration(collect(cal.target_points(9, W, H)))
    result = cal.validate(model, collect(cal.validation_points(W, H)))
    assert loo < 80
    assert result["accuracy_px"] < 60  # held-out dots, ~1/15 of a board button's width
    assert len(result["point_errors_px"]) == 4


def test_head_turn_is_compensated_when_seen_in_calibration():
    pts = cal.target_points(9, W, H)
    data = [(p, np.vstack([eye_features(*p, n=15, yaw=-5), eye_features(*p, n=15, yaw=5)])) for p in pts]
    model, _ = cal.fit_calibration(data)
    turned = cal.validate(model, collect(cal.validation_points(W, H), yaw=4))
    assert turned["accuracy_px"] < 80


def test_simple_model_is_preferred_on_clean_data():
    model, _ = cal.fit_calibration(collect(cal.target_points(9, W, H)))
    assert len(model.x.names) <= 2 and len(model.y.names) <= 2


def test_outlier_samples_are_dropped():
    s = eye_features(800, 450)
    s[:3, :2] += 0.3  # three wild frames (a saccade)
    assert len(cal.drop_outliers(s)) == len(s) - 3


def test_too_few_points_is_an_error():
    with pytest.raises(ValueError):
        cal.fit_calibration(collect(cal.target_points(9, W, H)[:3]))


def test_profile_round_trip(tmp_path):
    model, loo = cal.fit_calibration(collect(cal.target_points(5, W, H)))
    cal.Profile("U001", (W, H), model, loo, {"accuracy_px": 42.0}).save(tmp_path)
    p = cal.Profile.load("U001", tmp_path)
    assert p.model.design == model.design
    assert p.screen == (W, H) and p.accuracy_px == 42.0
    x = eye_features(800, 450, n=1)
    assert np.allclose(p.model.predict(x), model.predict(x))
    assert cal.list_users(tmp_path) == ["U001"]
    cal.delete_profile("U001", tmp_path)
    assert cal.Profile.load("U001", tmp_path) is None


def test_one_euro_filter_steadies_jitter_but_follows_a_jump():
    f = OneEuroFilter()
    noisy = [f(500 + rng.normal(0, 20), i / 30) for i in range(60)]
    assert np.std(noisy[30:]) < 8
    out = [f(1200.0, 2 + i / 30) for i in range(10)]
    assert out[-1] > 1100  # reaches the new spot within ~0.3 s
