# Eye-Gaze Communication System: Batch 1

A webcam (or Tobii) eye-gaze interface for people who communicate with their eyes. The user looks at one of nine words on a board, and holding their gaze for 3–5 seconds selects the word, which is then spoken aloud. Every session is recorded, and one command builds the final gaze dataset and evaluation report.

```
camera / Tobii ─► face & eye detection ─► calibration (gaze → screen pixels) ─► dwell selection ─► dataset & evaluation
   Team 1             Team 2                    Team 3                             Team 4              Team 5
```

This folder is the integrated, final version of the five team modules in this repository. Each module below is the cleaned-up version of one team's work.

| Module | Team | What it does |
|---|---|---|
| `gaze/sources.py` | 1 · 26BCB0165 | Webcam capture in a background thread, Tobii (Pro SDK) and mouse input, One Euro smoothing |
| `gaze/eyes.py` | 2 · 26BCE0341 | MediaPipe face mesh: iris position in each eye, blink (EAR, adapts to the user), head pose |
| `gaze/calibration.py` | 3 · 26BME0222 | 5/9-point calibration, ridge regression with model selection, held-out accuracy, user profiles |
| `gaze/dwell.py` | 4 · 26BIT0206 | Dwell timer with blink tolerance and cooldown; `GAZE_ENTER` / `DWELL_PROGRESS` / `GAZE_LEAVE` / `BUTTON_SELECTED` |
| `gaze/recorder.py`, `gaze/evaluate.py` | 5 · 26BIT0140 | Session recording, cleaning, accuracy and selection-time metrics, charts, report |
| `gaze/ui/app.py` | all | One window: home → calibration → board → experiment |

Team 1 had not posted a module when this was integrated, so `sources.py` was written for it. 26BCB0165 should review it and add the Tobii Eye Tracker 5 code (see Limits).

## Setup

Use Python 3.10–3.12 with Tkinter. The Windows and macOS installers include Tkinter. On Linux, install the `tk` package.

```
cd eye_gaze_system
python -m venv .venv
.venv\Scripts\activate             # Windows  ·  source .venv/bin/activate (Linux/macOS)
pip install -r requirements.txt
python run.py check                # camera + eye detection test: aim for "usable gaze" above 80 %
```

The face model ships in `models/`, so nothing is downloaded.

## Use

```
python run.py                      # the app
python run.py --source mouse       # no camera: the mouse plays the gaze (demos, testing)
python run.py --source tobii       # Tobii Pro SDK tracker (pip install tobii-research)
python run.py --user U001 --experiment   # straight into calibration + the 3/4/5 s experiment
python run.py evaluate             # dataset + report from every recorded session
python -m pytest tests -q          # 26 tests, no camera needed
```

Other options: `--camera 1`, `--points 5`, `--dwell 4`, `--trials 5`, `--windowed`, `--no-speech`.

1. **Home** (operator): type or pick a user ID, choose the dwell time, then **Start board** or **Run experiment**. A returning user's calibration is reused if the screen size is unchanged. **Recalibrate** forces a new one.
2. **Calibration** (about 25 s, no keys needed): the user follows a dot with their eyes over 9 points, then 4 check points. The result screen shows each dot and where the gaze landed, with the accuracy in pixels. Press Enter to accept or R to repeat.
3. **Board**: look at a word. The button fills up while the gaze stays on it. When it is full, the word is selected, flashes green and is spoken. Blinks and brief jitter (under 0.25 s) don't reset the timer.
   - Keys: **3/4/5** dwell time · **C** cursor · **E** experiment · **Esc** home · **F11** fullscreen.
4. **Experiment**: 3 random targets at each dwell time (3, 4 and 5 s, in random block order). The target is outlined in yellow. A trial ends when a button is selected or after 20 s (timeout). At the end, a summary of accuracy and mean selection time is shown.

Sit 50–70 cm from the screen with your face lit from the front, and keep the same position after calibrating.

## Data (`data/`, not committed: it contains personal data)

| File | Contents |
|---|---|
| `profiles/<user>.json` | Calibration model, screen size, accuracy |
| `sessions/<user>_<date>_<time>/session.json` | User, source, screen, calibration accuracy, experiment summary |
| `…/samples.csv` | Every gaze sample (~30/s): time, phase, target, x, y, face, blink, valid, iris position, EAR, head pose (the raw gaze dataset) |
| `…/attempts.csv` | One row per dwell attempt |
| `…/trials.csv` | One row per experiment trial |
| `results/final_gaze_dataset.csv` | All attempts from all sessions, cleaned |
| `results/report.md`, `evaluation.png`, `summary_by_*.csv`, `sessions.csv` | Evaluation |

`final_gaze_dataset.csv` has the columns from the brief:
`user_id, timestamp, gaze_x, gaze_y, target_button, expected_button, fixation_time, blink, selected, successful_selection, dwell_s, mode, trial, source, session_id`.

The report gives:
- Selection accuracy and mean selection time per dwell time, per user, and per source (webcam vs Tobii).
- Data quality per session: face detection %, usable gaze %, blinks per minute.
- Calibration error per user.

## What changed from the separate modules

- **One program instead of five.** There is one camera loop, one calibration, one dwell implementation and one data format, where before they were duplicated across folders.
- **Responsive.** Camera capture and face detection run in a background thread. Before, they ran inside the UI loop, which froze the interface on every frame.
- **More accurate gaze mapping.**
  - Before: a linear fit on 9 averaged readings, using iris position only.
  - Now: every frame per dot, with outliers removed.
  - Now: head pose and face position are features, so small head movements are compensated.
  - Now: the model is chosen by leave-one-point-out error.
  - Now: accuracy is measured on 4 dots that were never used for fitting.
- **Hands-free calibration.** The dots advance automatically. The old version needed SPACE for every dot, which the target users can't press.
- **Smoother cursor.** A One Euro filter replaces the plain average: it smooths while the gaze is still and keeps up when it jumps (about 70 ms to reach a new target).
- **Experiment.** Trials now time out, so a failed trial is recorded instead of hanging. Each trial records its expected target, which the dataset needs to label success.
- **Evaluation.** The dataset carries webcam vs Tobii, so the brief's comparison falls out of the same report.

## Limits

- **Webcam accuracy.** Expect roughly 50–150 px with good light and a still head. That is enough for the 3×3 board, not for small targets. The calibration screen reports the number every time.
- **Tobii Eye Tracker 5.** This is a consumer device, and the Tobii Pro SDK (`tobii-research`) does not support it. It needs the Tobii Stream Engine / Game Integration API (Windows), which would go into `TobiiSource` in `sources.py` with the same `poll()` interface. Tobii Pro trackers work as is.
- **Speech.** Uses the operating system's voice: Windows SAPI, macOS `say`, or Linux `spd-say` / `espeak`. Batch 2's text-to-speech module can replace `gaze/speech.py`.
