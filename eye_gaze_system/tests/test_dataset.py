"""Recording a session and evaluating it (Team 5's pipeline end to end)."""

import pandas as pd

from gaze import evaluate
from gaze.config import GazeSample
from gaze.dwell import DwellDetector
from gaze.recorder import SessionRecorder

BUTTONS = {"WATER": (0, 0, 100, 100), "HELP": (200, 0, 100, 100)}


def play(rec, det, path, mode="free", trial="", target=""):
    """Feed (t, x, y, blink) samples through the dwell detector into the recorder."""
    selected = None
    for t, x, y, blink in path:
        s = GazeSample(t, x, y, face=True, blink=blink, valid=x is not None, raw={"iris_x": 0.5})
        rec.sample(s, mode, target)
        for ev in det.update(x, y, t):
            rec.event(ev, det.dwell_s, mode, trial, target)
            if ev.type == "BUTTON_SELECTED":
                selected = ev.button
    return selected


def look(x, y, t0, t1, blink_at=None):
    return [(t0 + i / 30, None if blink_at and abs(t0 + i / 30 - blink_at) < 0.05 else x,
             None if blink_at and abs(t0 + i / 30 - blink_at) < 0.05 else y,
             bool(blink_at and abs(t0 + i / 30 - blink_at) < 0.05)) for i in range(int((t1 - t0) * 30))]


def test_session_to_report(tmp_path):
    sessions, results = tmp_path / "sessions", tmp_path / "results"
    rec = SessionRecorder("U001", "mouse", (300, 100), sessions)
    det = DwellDetector(BUTTONS, dwell_s=1.0, grace_s=0.2)
    t = 1_800_000_000.0
    # trial 1: glance at HELP (abandoned), then select WATER (correct, with a blink)
    sel = play(rec, det, look(250, 50, t, t + 0.5) + look(50, 50, t + 0.8, t + 2.6, blink_at=t + 1.5),
               "experiment", 1, "WATER")
    rec.trial(1, 1.0, "WATER", sel, 2.0, 2, False)
    # trial 2: selects HELP instead of WATER (wrong)
    sel = play(rec, det, look(250, 50, t + 3, t + 4.5), "experiment", 2, "WATER")
    rec.trial(2, 1.0, "WATER", sel, 1.2, 1, False)
    # free use
    play(rec, det, look(50, 50, t + 10, t + 11.5))
    rec.emergency(t + 20, 3, 1.0)
    rec.save_info(calibration={"accuracy_px": 55.0})
    rec.close()

    attempts = pd.read_csv(rec.dir / "attempts.csv")
    assert list(attempts["selected"]) == ["no", "yes", "yes", "yes", "yes"]
    assert list(attempts["success"]) == ["no", "yes", "no", "yes", "yes"]
    assert list(attempts["mode"])[-1] == "blink"
    assert attempts.loc[1, "blink"] == "yes"

    report = evaluate.run(sessions, results)
    data = pd.read_csv(results / "final_gaze_dataset.csv")
    assert list(data.columns) == evaluate.DATASET_COLUMNS and len(data) == 5
    assert "EMERGENCY triggered by blinking: 1" in report
    by_dwell = pd.read_csv(results / "summary_by_dwell.csv")
    assert by_dwell.loc[0, "accuracy_pct"] == 50.0
    assert by_dwell.loc[0, "dwell_attempts"] == 4  # the blink emergency is not a dwell attempt
    assert "50.0% selection accuracy" in report
    assert (results / "evaluation.png").stat().st_size > 10_000
    sessions_csv = pd.read_csv(results / "sessions.csv")
    assert sessions_csv.loc[0, "calibration_error_px"] == 55.0


def test_closing_a_session_keeps_an_open_attempt(tmp_path):
    rec = SessionRecorder("U009", "mouse", (300, 100), tmp_path / "sessions")
    det = DwellDetector(BUTTONS, dwell_s=5.0, grace_s=0.2)
    play(rec, det, look(50, 50, 1_800_000_000.0, 1_800_000_001.0))  # still dwelling at the end
    rec.close()
    attempts = pd.read_csv(rec.dir / "attempts.csv")
    assert len(attempts) == 1
    assert attempts.loc[0, "button"] == "WATER" and attempts.loc[0, "selected"] == "no"


def test_cleaning_drops_bad_rows():
    a = pd.DataFrame([
        {"user_id": "U1", "button": "WATER", "fixation_time": 3.0, "dwell_s": 3.0, "selected": "yes"},
        {"user_id": "U1", "button": "NOPE", "fixation_time": 3.0, "dwell_s": 3.0, "selected": "yes"},
        {"user_id": "U1", "button": "WATER", "fixation_time": -1, "dwell_s": 3.0, "selected": "no"},
        {"user_id": "U1", "button": "WATER", "fixation_time": 3.0, "dwell_s": 3.0, "selected": "yes"},
    ]).reindex(columns=evaluate.ATTEMPT_COLUMNS)
    a["user_id"], a["button"] = a["user_id"].fillna("U1"), a["button"]
    data, counts = evaluate.clean_attempts(a)
    assert counts == {"raw": 4, "invalid": 2, "duplicates": 1, "no_gaze_position": 1, "final": 1}


def test_cleaning_requires_a_user_id():
    a = pd.DataFrame([
        {"user_id": "   ", "button": "WATER", "fixation_time": 3.0, "dwell_s": 3.0, "selected": "yes"},
        {"user_id": "U1", "button": "WATER", "fixation_time": 3.0, "dwell_s": 3.0, "selected": "yes"},
    ]).reindex(columns=evaluate.ATTEMPT_COLUMNS)
    data, counts = evaluate.clean_attempts(a)
    assert counts["invalid"] == 1 and len(data) == 1


def test_no_sessions_is_a_message(tmp_path):
    assert "No sessions" in evaluate.run(tmp_path, tmp_path / "out")
