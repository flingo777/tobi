# Eye-Gaze Communication System: Batch 1

A webcam (or Tobii) eye-gaze interface for people who communicate with their eyes. The user looks at one of eight words on a board, and holding their gaze for 3–5 seconds selects the word, which is then spoken aloud. Blinking three times quickly raises an EMERGENCY alarm from anywhere on the board. Every session is recorded, and one command builds the final gaze dataset and evaluation report.

```
camera / Tobii ─► face & eye detection ─► calibration (gaze → screen pixels) ─► dwell selection ─► dataset & evaluation
   Team 1             Team 2                    Team 3                             Team 4              Team 5
```

This folder is the integrated, final version of the five team modules in this repository. Each module below is the cleaned-up version of one team's work.

| Module | Team | What it does |
|---|---|---|
| `gaze/sources.py` | 1 · 26BCB0165 | Webcam 1280×720 at 30 fps in a background thread, Tobii (Pro SDK) and mouse input, One Euro cursor smoothing |
| `gaze/eyes.py` | 2 · 26BCE0341 | MediaPipe face mesh: iris position against the eye corners, eye openness, bad-reading rejection, two-eye fusion, blink (EAR per eye, adapts to the user), head pose |
| `gaze/calibration.py` | 3 · 26BME0222 | 5/9-point calibration, one small linear model per axis chosen by leave-one-dot-out error, held-out accuracy, user profiles |
| `gaze/dwell.py` | 4 · 26BIT0206 | Dwell timer with blink tolerance, sticky button edges and cooldown; `GAZE_ENTER` / `DWELL_PROGRESS` / `GAZE_LEAVE` / `BUTTON_SELECTED`; the blink pattern for EMERGENCY |
| `gaze/recorder.py`, `gaze/evaluate.py` | 5 · 26BIT0140 | Session recording, cleaning, accuracy and selection-time metrics, charts, report |
| `gaze/ui/` | all | One window: home → positioning → calibration → board (live camera behind the words) → experiment |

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
python run.py --source mouse       # no camera: the mouse plays the gaze, holding the button = a blink
python run.py --source tobii       # Tobii Pro SDK tracker (pip install tobii-research)
python run.py --user U001 --experiment   # straight into calibration + the 3/4/5 s experiment
python run.py evaluate             # dataset + report from every recorded session
python -m pytest tests -q          # 43 tests, no camera needed
```

Other options: `--camera 1`, `--points 5`, `--dwell 4`, `--trials 5`, `--blinks 3`, `--blink-window 2`, `--windowed`, `--no-speech`.

1. **Home** (operator): the live camera shows whether the face is well placed. Type or pick a user ID, choose the dwell time, then **Start board** or **Run experiment**. A returning user's calibration is reused if the screen size is unchanged. **Recalibrate** forces a new one.
2. **Positioning**: the camera fills the screen with a face guide and tips ("move closer", "face the screen"). Calibration starts by itself after the position has been good for 2 s, or press Space.
3. **Calibration** (about 30 s, no keys needed): the user follows a dot with their eyes over 9 points, then 4 check points. The result screen shows each dot and where the gaze landed, with the accuracy in pixels on the check dots. Press Enter to accept or R to repeat.
4. **Board**: 8 words around a clear middle cell. The live camera stays visible behind the words, with eye outlines that turn red while the eyes are closed.
   - Look at a word: the button fills up while the gaze stays on it, and when it is full the word is selected, flashes green and is spoken.
   - The **middle cell** shows the user's face and never selects anything, so it is a safe place to rest the eyes. It also shows the blink state (eyes open/closed, blink count, camera fps), flashes on every blink, and warns when the face is lost.
   - **EMERGENCY**: blink 3 times within 2 seconds, wherever you are looking. The dots in the middle cell count the blinks. The whole screen turns red, a beep sounds and the emergency phrase is spoken every 5 s until a caregiver presses **Space**. Natural blinks (every few seconds) and resting the eyes (closed > 0.8 s) don't count. Change it with `--blinks N --blink-window S`, or turn it off with `--blinks 0`.
   - The header shows the last message, the clock and the recent message history.
   - Blinks and brief jitter (under 0.3 s) don't reset the timer.
   - A button keeps the gaze until it moves 40 px past its edge, so wobble at the border doesn't restart the timer.
   - Keys: **3/4/5** dwell time · **P** pause (no selections) · **C** cursor · **V** camera on/off · **R** recalibrate · **E** experiment · **Esc** home · **F11** fullscreen.
   - In mouse mode, holding the left mouse button plays closed eyes, so blinks and EMERGENCY can be tried without a camera.
5. **Experiment**: 3 random targets (from the 8 board words) at each dwell time (3, 4 and 5 s, in random block order). The target is outlined in yellow. A trial ends when a button is selected or after 20 s (timeout). At the end, a summary of accuracy and mean selection time is shown.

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
- How many EMERGENCY alarms were raised by blinking (logged in the dataset with `mode = blink`).
- Data quality per session: face detection %, usable gaze %, blinks per minute.
- Calibration error per user.

## What changed from the separate modules

- **One program instead of five.** There is one camera loop, one calibration, one dwell implementation and one data format, where before they were duplicated across folders.
- **Responsive.** Camera capture and face detection run in a background thread. Before, they ran inside the UI loop, which froze the interface on every frame.
- **More accurate gaze mapping.** On a real recorded calibration, the error on unseen dots fell from 382 px to 99 px with the new model alone.
  - Iris position is measured against the eye corners, which barely move, instead of the eyelids.
  - Eye openness is used for vertical gaze, because the upper lid follows the eye when looking down.
  - Each dot is summarised by the median of its frames, after removing outliers.
  - Each axis gets its own small linear model. Its inputs (iris, openness, head pitch/yaw, face position) are chosen by leave-one-dot-out error, and the simplest model wins when results are close.
  - Accuracy is measured on 4 check dots the model never saw, and the final model then also learns from them.
- **30 fps.** The camera was dropping to 15 fps in dim light (`exposure_dynamic_framerate`, now switched off on Linux) and with a 1-frame buffer, now removed.
- **Hands-free calibration.** The dots advance automatically. The old version needed SPACE for every dot, which the target users can't press.
- **Smoother cursor.** A One Euro filter replaces the plain average: it smooths while the gaze is still and keeps up when it jumps (about 70 ms to reach a new target).
- **Experiment.** Trials now time out, so a failed trial is recorded instead of hanging. Each trial records its expected target, which the dataset needs to label success.
- **Evaluation.** The dataset carries webcam vs Tobii, so the brief's comparison falls out of the same report.

## Limits

- **Webcam accuracy.** Expect roughly 50–150 px with good light and a still head. If the cursor drifts later (head moved, different seat), press **R** on the board to recalibrate. That is enough for the 3×3 board, not for small targets. The calibration screen reports the number every time.
- **Tobii Eye Tracker 5.** This is a consumer device, and the Tobii Pro SDK (`tobii-research`) does not support it. It needs the Tobii Stream Engine / Game Integration API (Windows), which would go into `TobiiSource` in `sources.py` with the same `poll()` interface. Tobii Pro trackers work as is.
- **Speech.** Uses the operating system's voice: Windows SAPI, macOS `say`, or Linux `spd-say` / `espeak`. Batch 2's text-to-speech module can replace `gaze/speech.py`.
