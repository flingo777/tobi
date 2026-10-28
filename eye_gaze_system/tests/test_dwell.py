"""Dwell rules (Team 4's test cases, ported)."""

import math

import pytest

from gaze.dwell import BUTTON_SELECTED, GAZE_LEAVE, DwellDetector

B = {"WATER": (0, 0, 100, 100), "FOOD": (200, 0, 100, 100)}


def run(det, samples):
    out = []
    for t, x, y in samples:
        out += [(e.type, e.button) for e in det.update(x, y, t)]
    return out


def steady(x, y, t0, t1, dt=0.03):
    return [(t0 + i * dt, x, y) for i in range(int(round((t1 - t0) / dt)) + 1)]


@pytest.mark.parametrize("dwell", [3.0, 4.0, 5.0])
def test_selects_after_dwell_time_not_before(dwell):
    assert ("BUTTON_SELECTED", "WATER") not in run(DwellDetector(B, dwell), steady(50, 50, 0, dwell - 0.1))
    assert ("BUTTON_SELECTED", "WATER") in run(DwellDetector(B, dwell), steady(50, 50, 0, dwell + 0.05))


def test_leaving_resets_timer():
    ev = run(DwellDetector(B, 3, grace_s=0.1), steady(50, 50, 0, 2) + steady(150, 150, 2.03, 2.5)
             + steady(50, 50, 2.53, 4.5))
    assert (GAZE_LEAVE, "WATER") in ev and (BUTTON_SELECTED, "WATER") not in ev


def test_blink_shorter_than_grace_keeps_timer():
    blink = [(1.03, None, None), (1.06, None, None), (1.09, None, None)]
    ev = run(DwellDetector(B, 3, grace_s=0.2), steady(50, 50, 0, 1) + blink + steady(50, 50, 1.12, 3.05))
    assert (BUTTON_SELECTED, "WATER") in ev


def test_long_loss_resets_timer():
    lost = [(1 + i * 0.03, None, None) for i in range(1, 20)]
    ev = run(DwellDetector(B, 3, grace_s=0.2), steady(50, 50, 0, 1) + lost + steady(50, 50, 1.6, 3.5))
    assert (GAZE_LEAVE, "WATER") in ev and (BUTTON_SELECTED, "WATER") not in ev


def test_switching_selects_the_new_button():
    ev = run(DwellDetector(B, 1, grace_s=0.1), steady(50, 50, 0, 0.5) + steady(250, 50, 0.53, 1.8))
    assert (BUTTON_SELECTED, "FOOD") in ev and (BUTTON_SELECTED, "WATER") not in ev


def test_cooldown_prevents_repeat():
    ev = run(DwellDetector(B, 1, cooldown_s=2), steady(50, 50, 0, 2.5))
    assert ev.count((BUTTON_SELECTED, "WATER")) == 1


def test_fixation_time_is_reported():
    det = DwellDetector(B, 3)
    events = [e for t, x, y in steady(50, 50, 0, 3.1) for e in det.update(x, y, t)]
    sel = [e for e in events if e.type == BUTTON_SELECTED][0]
    assert sel.fixation_time == pytest.approx(3.0, abs=0.04) and sel.progress == 1.0


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, "50"])
def test_invalid_coordinates_are_no_gaze(bad):
    assert DwellDetector(B).button_at(bad, 50) is None


def test_time_never_runs_backwards():
    det = DwellDetector(B, 1.0)
    ev = run(det, [(0.0, 50, 50), (0.0, 50, 50), (0.5, 50, 50), (0.4, 50, 50), (1.1, 50, 50)])
    assert (BUTTON_SELECTED, "WATER") in ev


def test_borders_are_inside():
    det = DwellDetector(B)
    assert det.button_at(0, 0) == det.button_at(100, 100) == "WATER"
    assert det.button_at(150, 50) is None


def test_dwell_must_be_positive():
    with pytest.raises(ValueError):
        DwellDetector(B, 0)


def test_sticky_edge_keeps_the_dwell_going():
    jitter = [(i * 0.03, 105 if i % 4 < 2 else 95, 50) for i in range(110)]  # wobbles 5 px past the edge
    assert (BUTTON_SELECTED, "WATER") in run(DwellDetector(B, 3, grace_s=0.0, stick_px=20), jitter)
    assert (BUTTON_SELECTED, "WATER") not in run(DwellDetector(B, 3, grace_s=0.0, stick_px=0), jitter)
