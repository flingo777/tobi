"""Hand-offs between the teams' modules, without a camera or a display.

    python -m pytest integrated_system/tests -q
"""

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import tkinter  # noqa: F401
except ImportError:  # Team 3's module imports Tkinter at the top; its maths doesn't need it
    sys.modules["tkinter"] = types.ModuleType("tkinter")

import build_dataset  # noqa: E402
import teams  # noqa: E402
from sources import CalibratedGazeSource  # noqa: E402

team3 = teams.calibration()
dwell = teams.dwell_selection


class FakeTracker:
    """Plays back iris readings the way Team 2's EyeTracker returns them (None = blink)."""

    def __init__(self, readings):
        self.readings = list(readings)

    def read(self):
        return self.readings.pop(0)


def grid_calibration(w=1200, h=720):
    """9 calibration pairs where the iris ratio moves linearly with the screen point."""
    xs, ys = [200, w // 2, w - 200], [200, h // 2, h - 200]
    return [(0.4 + 0.2 * x / w, 0.45 + 0.1 * y / h, x, y) for y in ys for x in xs]


def test_team3_mapping_fits_team2_style_readings():
    pairs = grid_calibration()
    mapping = team3.fit_mapping(pairs)
    for rx, ry, tx, ty in pairs:
        x, y = team3.apply_mapping(mapping, rx, ry)
        assert abs(x - tx) < 1e-6 and abs(y - ty) < 1e-6
    assert max(team3.leave_one_out_errors(pairs)) < 1e-6


def test_source_maps_clamps_and_passes_blinks_as_none():
    mapping = team3.fit_mapping(grid_calibration())
    tracker = FakeTracker([(0.5, 0.5), None, (2.0, 2.0)])
    src = CalibratedGazeSource(tracker, mapping, team3.apply_mapping, 1200, 720, smoothing=1.0)
    x, y, _ = src.get_sample()
    assert (round(x), round(y)) == (600, 360)
    assert src.get_sample()[:2] == (None, None)  # Team 4 contract: blink -> None, never (0, 0)
    x, y, _ = src.get_sample()
    assert (x, y) == (1200, 720)  # off-screen reading is clamped to the canvas


def test_calibrated_gaze_selects_a_button_on_team4_detector():
    mapping = team3.fit_mapping(grid_calibration())
    reading = (0.4 + 0.2 * 600 / 1200, 0.45 + 0.1 * 360 / 720)  # looking at the screen centre
    src = CalibratedGazeSource(FakeTracker([reading] * 200), mapping, team3.apply_mapping, 1200, 720)
    detector = dwell.DwellDetector({"EMERGENCY": (400, 240, 400, 240)}, dwell_time=3.0)
    events = []
    for i in range(200):
        x, y, _ = src.get_sample()
        events += detector.update(x, y, t=i * 0.03)
    selected = [e for e in events if e.type == dwell.BUTTON_SELECTED]
    assert selected and selected[0].button == "EMERGENCY"
    assert selected[0].fixation_time == pytest.approx(3.0, abs=0.05)


def test_dataset_labels_experiment_and_free_rows():
    log = pd.DataFrame([
        # user, time, x, y, button, fixation, blink, selected, dwell
        ["U001", 100.0, 10, 10, "WATER", 1.2, 0, 0, 3.0],   # abandoned during trial 1
        ["U001", 102.0, 20, 20, "HELP", 3.0, 1, 1, 3.0],    # trial 1 selection, correct
        ["U001", 110.0, 30, 30, "FOOD", 4.0, 0, 1, 4.0],    # trial 2 selection, wrong button
        ["U001", 200.0, 40, 40, "EXIT", 3.1, 0, 1, 3.0],    # free use, completed
        ["U001", 201.0, 40, 40, "NOPE", 3.1, 0, 1, 3.0],    # unknown button -> removed
    ], columns=dwell.DwellLogger.FIELDS)
    trials = pd.DataFrame([
        ["U001", 1, 3.0, "HELP", "HELP", 1, 2.5, 99.5, 102.0],
        ["U001", 2, 4.0, "CALL", "FOOD", 0, 6.0, 103.0, 110.0],
    ], columns=["user_id", "trial", "dwell_setting", "target", "selected", "correct",
                "time_taken", "start_time", "end_time"])

    data, counts = build_dataset.build(log, trials)
    assert counts["invalid_removed"] == 1
    assert list(data.columns) == build_dataset.DATASET_COLUMNS
    assert list(data["mode"]) == ["experiment", "experiment", "experiment", "free"]
    assert list(data["selection_success"]) == ["no", "yes", "no", "yes"]
    assert list(data["expected_target"].astype("object")) == [3, 3, 4, pd.NA]
    assert list(data["blink"]) == ["no", "yes", "no", "no"]

    summary = build_dataset.summarise(data, trials)
    assert summary.loc[("U001", 3.0), "selection_accuracy_percent"] == 100.0
    assert summary.loc[("U001", 4.0), "selection_accuracy_percent"] == 0.0
