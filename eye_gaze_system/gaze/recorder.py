"""Team 5 (26BIT0140): recording the gaze dataset.

Each run of the app writes one folder, data/sessions/<user>_<date>_<time>/:

session.json   who, which source, screen size, calibration accuracy, start/end
samples.csv    every gaze sample (Team 1's raw gaze dataset): position, blink, eye features
attempts.csv   one row per dwell attempt: the dataset the brief asks for
               (User ID, Gaze X/Y, Target, Fixation Time, Blink, Selection, Timestamp)
trials.csv     one row per experiment trial: target, selected button, time, correct
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

from .config import SESSION_DIR, GazeSample
from .dwell import BUTTON_SELECTED, GAZE_ENTER, GAZE_LEAVE, DwellEvent

RAW_COLUMNS = ["iris_x", "iris_y", "open", "eyes", "eye_spread", "ear", "yaw", "pitch", "roll",
               "face_x", "face_y", "face_scale", "tobii_x", "tobii_y"]
SAMPLE_COLUMNS = ["t", "phase", "target", "x", "y", "face", "blink", "valid", *RAW_COLUMNS]
ATTEMPT_COLUMNS = ["user_id", "session_id", "source", "timestamp", "mode", "trial", "dwell_s",
                   "target", "button", "gaze_x", "gaze_y", "fixation_time", "blinks", "blink",
                   "selected", "success"]
TRIAL_COLUMNS = ["user_id", "session_id", "trial", "dwell_s", "target", "selected", "correct",
                 "selection_time", "attempts", "timed_out"]


def iso(t: float) -> str:
    return datetime.fromtimestamp(t).isoformat(timespec="milliseconds")


class _Csv:
    def __init__(self, path: Path, columns: list[str]):
        self.file = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=columns, extrasaction="ignore")
        self.writer.writeheader()

    def write(self, row: dict) -> None:
        self.writer.writerow(row)


class SessionRecorder:
    def __init__(self, user_id: str, source: str, screen: tuple[int, int], root: Path = SESSION_DIR):
        self.started = time.time()
        self.session_id = f"{user_id}_{datetime.now():%Y%m%d_%H%M%S}"
        self.dir = root / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.info = {"session_id": self.session_id, "user_id": user_id, "source": source,
                     "screen": list(screen), "started": iso(self.started)}
        self._samples = _Csv(self.dir / "samples.csv", SAMPLE_COLUMNS)
        self._attempts = _Csv(self.dir / "attempts.csv", ATTEMPT_COLUMNS)
        self._trials = _Csv(self.dir / "trials.csv", TRIAL_COLUMNS)
        self._attempt: dict | None = None
        self._was_blinking = False
        self.save_info()

    def save_info(self, **extra) -> None:
        self.info.update(extra)
        (self.dir / "session.json").write_text(json.dumps(self.info, indent=2))

    def sample(self, s: GazeSample, phase: str, target: str = "") -> None:
        row = {"t": f"{s.t:.3f}", "phase": phase, "target": target,
               "x": "" if s.x is None else round(s.x, 1), "y": "" if s.y is None else round(s.y, 1),
               "face": int(s.face), "blink": int(s.blink), "valid": int(s.valid), **s.raw}
        self._samples.write(row)
        a = self._attempt
        if a is not None:
            if s.x is not None:
                a["sx"] += s.x
                a["sy"] += s.y
                a["n"] += 1
            if s.blink and not self._was_blinking:
                a["blinks"] += 1
        self._was_blinking = s.blink

    def event(self, ev: DwellEvent, dwell_s: float, mode: str = "free", trial: int | str = "",
              target: str = "") -> None:
        """Feed dwell events; an attempt row is written when gaze leaves or the button is selected."""
        if ev.type == GAZE_ENTER:
            self._attempt = {"t": ev.t, "button": ev.button, "sx": 0.0, "sy": 0.0, "n": 0, "blinks": 0,
                             "dwell_s": dwell_s, "mode": mode, "trial": trial, "target": target}
        elif ev.type in (GAZE_LEAVE, BUTTON_SELECTED) and self._attempt is not None:
            self._write_attempt(ev.fixation_time, selected=ev.type == BUTTON_SELECTED)

    def _write_attempt(self, fixation_time: float, selected: bool) -> None:
        """Write the open attempt and clear it. Abandoned attempts are kept (selected=False)."""
        a, self._attempt = self._attempt, None
        if a is None:
            return
        success = selected and (a["mode"] != "experiment" or a["button"] == a["target"])
        self._attempts.write({
            "user_id": self.info["user_id"], "session_id": self.session_id, "source": self.info["source"],
            "timestamp": iso(a["t"]), "mode": a["mode"], "trial": a["trial"], "dwell_s": a["dwell_s"],
            "target": a["target"], "button": a["button"],
            "gaze_x": round(a["sx"] / a["n"], 1) if a["n"] else "",
            "gaze_y": round(a["sy"] / a["n"], 1) if a["n"] else "",
            "fixation_time": round(fixation_time, 3), "blinks": a["blinks"],
            "blink": "yes" if a["blinks"] else "no",
            "selected": "yes" if selected else "no", "success": "yes" if success else "no"})

    def emergency(self, t: float, blinks: int, dwell_s: float, trial: int | str = "") -> None:
        """An EMERGENCY triggered by the blink pattern (mode 'blink'; no gaze position involved)."""
        self._attempt = None
        self._attempts.write({
            "user_id": self.info["user_id"], "session_id": self.session_id, "source": self.info["source"],
            "timestamp": iso(t), "mode": "blink", "trial": trial, "dwell_s": dwell_s, "target": "",
            "button": "EMERGENCY", "gaze_x": "", "gaze_y": "", "fixation_time": 0.0, "blinks": blinks,
            "blink": "yes", "selected": "yes", "success": "yes"})
        self.info["emergencies"] = self.info.get("emergencies", 0) + 1

    def trial(self, trial: int, dwell_s: float, target: str, selected: str, selection_time: float,
              attempts: int, timed_out: bool) -> None:
        self._trials.write({
            "user_id": self.info["user_id"], "session_id": self.session_id, "trial": trial,
            "dwell_s": dwell_s, "target": target, "selected": selected,
            "correct": "yes" if selected == target else "no",
            "selection_time": round(selection_time, 3), "attempts": attempts,
            "timed_out": "yes" if timed_out else "no"})

    def flush(self) -> None:
        for f in (self._samples, self._attempts, self._trials):
            f.file.flush()

    def close(self) -> None:
        # A session can end while the user is still dwelling: keep that attempt instead of losing it.
        if self._attempt is not None:
            self._write_attempt(max(time.time() - self._attempt["t"], 0.0), selected=False)
        self.save_info(ended=iso(time.time()), duration_s=round(time.time() - self.started, 1))
        for f in (self._samples, self._attempts, self._trials):
            f.file.close()
