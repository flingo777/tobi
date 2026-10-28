# Batch 1 Integrated System

This folder joins the team modules into one program:

```
Camera input        (Team 1, 26BCB0165; Team 2's FrameSource stands in until Team 1 posts)
      ↓
Face & eye detection   26BCE0341/                     iris position + blink, every frame
      ↓
Calibration & mapping  26BME0222_calibration screen/  user profiles, 9-point calibration
      ↓
Dwell & button select  26BIT0206_Button selection/    3x3 board, BUTTON_SELECTED, dwell_log.csv
      ↓
Dataset & evaluation   integrated_system/build_dataset.py  (Team 5's interaction schema)
```

Each team's folder stays as they posted it. The files here import those modules and connect them.

| File | What it does |
|---|---|
| `teams.py` | Imports each team's module from its own folder |
| `sources.py` | `EyeTracker` gives Team 3 Team 2's iris readings; `CalibratedGazeSource` is the webcam `GazeSource` Team 4 left as a placeholder |
| `main.py` | Runs Team 3's user and calibration screen, then Team 4's board on the calibrated gaze |
| `build_dataset.py` | Builds the final dataset, the evaluation report and Team 4's charts from the logs |
| `tests/` | Tests the hand-offs between modules without a camera |

## Setup

Use Python 3.10–3.12 with Tkinter. On Windows, keep "tcl/tk and IDLE" ticked in the installer. On Linux, install your distro's `tk` package.

```
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r integrated_system/requirements.txt
```

Run every command from the repository root. The face model ships in `26BCE0341/models/`, so nothing is downloaded.

## Run

```
python integrated_system/main.py                  # pick user -> calibrate (or reuse profile) -> board
python integrated_system/main.py --experiment     # same, then Team 4's 3 s / 4 s / 5 s trials
python integrated_system/main.py --source mouse   # no webcam: the mouse plays the gaze
python integrated_system/build_dataset.py         # afterwards: dataset + evaluation
python -m pytest integrated_system/tests -q       # tests
```

Other options: `--camera 1`, `--dwell 4`, `--windowed`, `--user U007` (mouse/tobii runs only), `--no-features`.

1. **Calibration screen (Team 3):** Click a user card or press 1–6. Look at each red dot and press SPACE. A returning user can press ENTER to reuse the saved profile.
2. **Communication board (Team 4):** Look at a button to fill its ring. After the dwell time, `BUTTON_SELECTED` fires, the button flashes and the phrase prints in the console (Batch 2 hooks its TTS into `speak()` in `main.py`). The 3/4/5 s selector and Experiment Mode work as in Team 4's GUI.
3. **ESC** quits.

The board is drawn at the same size as the calibration screen, so the calibrated pixels line up with the buttons. Keep the same seat and distance as during calibration.

## Output (`integrated_system/data/`, not committed: it holds personal data)

| File | Producer | Contents |
|---|---|---|
| `profiles/user_<n>.json` | Team 3 | Per-user calibration |
| `calibration_data.csv` | Team 3 | 9 points per calibration, with fit and leave-one-out error in pixels |
| `eye_features_<user>_<time>.csv` | Team 2 | Per-frame iris position, EAR, blink, head pose (raw observations) |
| `dwell_log.csv` | Team 4 | One row per dwell attempt |
| `experiment_trials.csv` | integrated | One row per experiment trial: target, selected button, time |
| `final_gaze_dataset.csv` | build_dataset | Final dataset (columns below) |
| `evaluation_report.txt`, `evaluation_summary.csv` | build_dataset | Success rate, selection accuracy and time per user and dwell setting |
| `dwell_analysis.csv/.png` | Team 4's `analyze_results.py` | Per-dwell-setting chart |

`final_gaze_dataset.csv` uses Team 5's interaction columns:
`timestamp, user_id, gaze_x, gaze_y, target_under_gaze, expected_target, fixation_time, blink, selection, selection_success`.
It adds four more: `target_button, expected_button, dwell_setting, mode`. Targets are numbered 1–9 row by row (WATER=1 … EXIT=9).

- In **experiment** mode, a row counts as successful when the dwell completed on the expected button.
- In **free** use, it counts as successful when the dwell completed.

## Still open

- **Team 1 (26BCB0165):** no module posted yet.
  - Webcam: their module only needs to yield Team 2's `Frame(image, timestamp, frame_id)`. Swap it in for `FrameSource` in `sources.py`.
  - Tobii: fill in `TobiiGazeSource` in Team 4's `dwell_selection.py`. `--source tobii` already uses it, but the placeholder returns no gaze until then.
- **Team 5 (26BIT0140):** their standalone app and scripts assume their fixed 1000×650 screen, so they stay as they are. The dataset here uses their column names, so it can be read the same way. Gaze pixels are in the size of the screen used.
- **Gaze accuracy:** webcam gaze accuracy is limited. Check the leave-one-out error that Team 3's screen prints after calibration before reading the selection numbers as gaze accuracy.
