# Face & Eye Detection Module

**Batch 1 — Eye-Gaze Interface + Gaze Data Collection · Team 2 · 26BCE0341**

Takes camera frames from the Input module (Team 1), finds the face, eyes, facial
landmarks and iris, detects blinks, and outputs one `EyeFeatures` record per frame
for Calibration (Team 3) and the Dataset (Team 5).

```
Team 1 Input ──Frame──▶ [ Face & Eye Detection ] ──EyeFeatures──▶ Team 3 Calibration
                                    │
                                    └──── CSV log ────▶ Team 5 Dataset & Evaluation
```

## Pipeline

| Stage | File | Method |
|---|---|---|
| A. Preprocess | `preprocess.py` | BGR→RGB/gray, optional CLAHE for dim light |
| B. Face detection | `face_detector.py` | MediaPipe Face Landmarker (primary) · Haar cascade (baseline) |
| C. Facial landmarks | `face_detector.py`, `landmarks.py` | 478-point face mesh incl. 10 iris points |
| D. Eye region | `iris.py` | Bounding box around each eye's 16-point contour |
| E. Iris / pupil | `iris.py` | Iris ring landmarks (centre + radius) · classical dark-blob threshold for Haar |
| F. Blink | `blink.py` | Eye Aspect Ratio < threshold for ≥ 2 consecutive frames; optional per-user threshold |
| G. Head pose | `head_pose.py` | Yaw/pitch/roll from MediaPipe's facial transformation matrix |
| H. Assembly | `pipeline.py` | `EyeDetector.process(frame) → EyeFeatures` |

**Normalised iris position (`gaze_ratio`).** The iris centre is expressed in the eye's
own coordinate frame: x along the corner-to-corner axis, y between the eyelids, both
0–1. Because it's relative to the eye, it doesn't change with face distance, position in
the image or head roll. Team 3 maps it to screen coordinates during calibration.

**Eye Aspect Ratio.** `EAR = (|p2−p6| + |p3−p5|) / (2|p1−p4|)`. It is about 0.25–0.35
for an open eye and drops towards 0 when the eye closes.

## Output contract (`eye_detection/schema.py`)

**To Team 3** (live function call):

```python
from eye_detection import EyeDetector

detector = EyeDetector()
features = detector.process(frame)          # frame = Frame(image, timestamp, frame_id)
if features.valid:
    screen_xy = calibrator.map(features.gaze_ratio)
```

| Field | Meaning |
|---|---|
| `timestamp` | From Team 1, unchanged; the join key for every team |
| `gaze_ratio` | (x, y) 0–1, mean of both eyes. Main calibration input |
| `left/right.iris_ratio` | Per-eye values |
| `left/right.iris_center` | Iris centre in image pixels (also in the CSV as `*_iris_px/py`) |
| `head_pose` | (yaw, pitch, roll) degrees |
| `valid` | False when there's no face, a blink, or the eyes are unreadable. Skip these frames |

**To Team 5** (CSV, one row per frame including missing-face frames):

```
user_id,timestamp,frame_id,backend,face_detected,valid,gaze_ratio_x,gaze_ratio_y,
left_iris_x,left_iris_y,right_iris_x,right_iris_y,
left_iris_px,left_iris_py,right_iris_px,right_iris_py,ear_left,ear_right,blink,yaw,pitch,roll,confidence
```

Conventions: `left`/`right` = the subject's own eyes. Coordinates are in the raw,
un-mirrored camera image. `timestamp` is Unix seconds.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
```

Model files are in `models/`: `face_landmarker.task` (MediaPipe) and the two Haar cascades.

## Run

```bash
python scripts/run_live.py                          # webcam, MediaPipe
python scripts/run_live.py --backend haar           # classical baseline
python scripts/run_live.py --user U01 --record      # log CSV to data/
python scripts/run_live.py --adaptive-blink --clahe # per-user blink threshold, low light
python scripts/analyze_session.py data/eye_features_U01_*.csv   # stats + graph → reports/
python -m pytest -q                                 # unit tests
```

Keys in the live window: `q` quit · `r` start/stop recording · `m` show face mesh · `s` screenshot.

## Review 1 demo script

1. **Architecture.** Show the pipeline table above and where the module sits between Teams 1 → 3 / 5.
2. **Live MediaPipe.** `run_live.py`, press `m` to show the 478-point mesh, then look
   left/right/up/down and point out the iris-ratio dot moving in the top-right panel.
3. **Blink.** Blink a few times. The EAR graph at the bottom dips below the red threshold
   line, "BLINK" appears and the counter increases.
4. **Baseline.** `run_live.py --backend haar` shows the classical method: boxes only, no blink,
   and noisier pupil detection. This is the reason for choosing MediaPipe.
5. **Data.** Press `r`, record about 30 s, then run `analyze_session.py` on the CSV.
   Show the detection rate, blink rate and graph.
6. **Tests.** `pytest`: geometry, EAR, blink logic and CSV contract.

## Status

| Done (Review 1) | Next |
|---|---|
| MediaPipe face, landmarks, iris, eye regions | Tune blink threshold on real users (glasses, lighting) |
| EAR blink detector (fixed + adaptive) | Compare webcam blink/detection with Tobii recordings |
| Head pose | Integrate with Team 1's real input module |
| Haar + threshold baseline | Hand `EyeDetector` to Team 3 for calibration |
| CSV logging + session analysis | Multi-user robustness tests |
| Unit tests | |

**Tobii note:** the Tobii Eye Tracker 5 SDK is Windows-only. Tobii comparison data will
come from Team 1 on a Windows machine and be aligned with this module's CSV by `timestamp`.
