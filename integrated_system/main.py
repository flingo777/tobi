"""Batch 1 integrated system: camera -> eye detection -> calibration -> dwell board -> dataset.

    python integrated_system/main.py                     # webcam: pick user, calibrate, use the board
    python integrated_system/main.py --experiment        # same, then Team 4's 3/4/5 s experiment
    python integrated_system/main.py --source mouse      # no camera: the mouse plays the gaze
    python integrated_system/build_dataset.py            # afterwards: final dataset + evaluation

Phase 1 (Team 3's screen): choose a user, reuse their saved calibration or run
the 9-point calibration. Gaze readings come from Team 2's detector.
Phase 2 (Team 4's board): the calibrated gaze drives the 3x3 dwell board.
Every attempt goes to data/dwell_log.csv, experiment trials to
data/experiment_trials.csv and Team 2's per-frame features to
data/eye_features_<user>_<time>.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import teams  # noqa: E402
from teams import DATA_DIR  # noqa: E402

TRIAL_COLUMNS = ["user_id", "trial", "dwell_setting", "target", "selected", "correct",
                 "time_taken", "start_time", "end_time"]

PHRASES = {  # same phrases as Team 4's demo hook; Batch 2's TTS replaces speak()
    "WATER": "Please give me some water.",
    "FOOD": "I am hungry, I want food.",
    "HELP": "Please help me.",
    "CALL": "Please call my caregiver.",
    "EMERGENCY": "Emergency! I need immediate assistance!",
    "MESSAGE": "I want to send a message.",
    "ENTERTAIN": "Turn on entertainment.",
    "SPEAK": "I would like to speak.",
    "EXIT": "Goodbye.",
}


def speak(button: str) -> None:
    print(f'[Batch 2 hook] {button} -> "{PHRASES.get(button, button)}"')


def calibrate(team3, tracker):
    """Run Team 3's user selection + calibration. Returns the user's calibration, or None if they quit."""
    import tkinter as tk

    root = tk.Tk()
    app = team3.ProfileApp(root, tracker)
    result = {}

    def watch():
        if app.state == "live" and app.mapping is not None:
            result.update(user_id=app.user_id, mapping=app.mapping, size=(app.w, app.h))
            app.state = "handoff"  # stop Team 3's live cursor; the board takes over
            app.close_log()
            app.say(f"User {app.user_id} is ready - opening the communication board", "lime")
            root.after(1200, root.destroy)
            return
        root.after(100, watch)

    watch()
    root.mainloop()
    return result or None


def board_class(dwell_gui):
    """Team 4's GazeApp, plus a per-trial CSV so Team 5 knows the expected target."""

    class Board(dwell_gui.GazeApp):
        def __init__(self, *args, trials_path: Path, size=None, fullscreen=True, **kwargs):
            self.trials_path = Path(trials_path)
            self._trial_wall_start = None
            super().__init__(*args, **kwargs)
            if size:  # same canvas size as the calibration, so the mapping stays valid
                self.root.geometry(f"{size[0]}x{size[1]}")
            if fullscreen:
                self.root.attributes("-fullscreen", True)

        def start_next_trial(self):
            self._trial_wall_start = time.time()
            super().start_next_trial()

        def handle_experiment_selection(self, selected_button):
            done = len(self.experiment_results)
            super().handle_experiment_selection(selected_button)
            if len(self.experiment_results) > done:
                self._write_trial(self.experiment_results[-1])

        def _write_trial(self, r):
            new = not self.trials_path.exists() or self.trials_path.stat().st_size == 0
            with self.trials_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=TRIAL_COLUMNS)
                if new:
                    w.writeheader()
                w.writerow({
                    "user_id": self.logger.user_id, "trial": r["trial"],
                    "dwell_setting": r["dwell_setting"], "target": r["target"],
                    "selected": r["selected"], "correct": int(r["correct"]),
                    "time_taken": r["time_taken"],
                    "start_time": round(self._trial_wall_start or time.time(), 3),
                    "end_time": round(time.time(), 3),
                })

    return Board


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("webcam", "mouse", "tobii"), default="webcam",
                    help="gaze input (tobii is Team 1's placeholder until they post their module)")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--user", default="U001", help="user ID for mouse/tobii runs (webcam uses Team 3's user)")
    ap.add_argument("--dwell", type=float, default=3.0, choices=(3.0, 4.0, 5.0))
    ap.add_argument("--experiment", action="store_true", help="start Team 4's 3/4/5 s experiment")
    ap.add_argument("--windowed", action="store_true", help="normal window instead of fullscreen")
    ap.add_argument("--no-features", action="store_true", help="don't save Team 2's per-frame CSV")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dwell_gui = teams.dwell_gui()
    user_id, size, source, tracker = args.user, None, None, None

    if args.source == "webcam":
        from sources import CalibratedGazeSource, EyeTracker

        team3 = teams.calibration()
        team3.FULLSCREEN = not args.windowed
        try:
            tracker = EyeTracker(args.camera)
        except RuntimeError as err:
            print(err)
            return
        calib = calibrate(team3, tracker)
        if calib is None:
            return  # closed on Team 3's screen
        user_id, size = f"U{calib['user_id']:03d}", calib["size"]
        if not args.no_features:
            from eye_detection.recorder import FeatureRecorder
            tracker.recorder = FeatureRecorder(DATA_DIR, user_id)
        source = CalibratedGazeSource(tracker, calib["mapping"], team3.apply_mapping,
                                      *size, smoothing=team3.CURSOR_SMOOTHING)
    elif args.source == "tobii":
        source = teams.dwell_selection.TobiiGazeSource()

    app = board_class(dwell_gui)(
        user_id=user_id, dwell_time=args.dwell, gaze_source=source, on_selected=speak,
        log_path=str(DATA_DIR / "dwell_log.csv"), start_experiment=args.experiment,
        trials_path=DATA_DIR / "experiment_trials.csv", size=size,
        fullscreen=not args.windowed,
    )
    try:
        app.run()
    finally:
        if tracker is not None:
            tracker.close()
    print(f"\nLogs are in {DATA_DIR}. Next: python integrated_system/build_dataset.py")


if __name__ == "__main__":
    main()
