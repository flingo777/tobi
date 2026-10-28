"""Settings shared by all modules, and the sample type that flows between them."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
DATA_DIR = ROOT / "data"
PROFILE_DIR = DATA_DIR / "profiles"
SESSION_DIR = DATA_DIR / "sessions"
RESULTS_DIR = DATA_DIR / "results"

# The 9 words of the Batch 2 GUI. EMERGENCY is triggered by blinking (see Settings),
# so the board's middle cell stays clear: the user sees their face there and can rest their eyes on it.
BUTTONS = ("WATER", "FOOD", "HELP", "CALL", "EMERGENCY", "MESSAGE", "ENTERTAIN", "SPEAK", "EXIT")
EMERGENCY = "EMERGENCY"
BOARD = ("WATER", "FOOD", "HELP",
         "CALL", None, "MESSAGE",
         "ENTERTAIN", "SPEAK", "EXIT")  # row by row; None = the clear middle cell
BOARD_BUTTONS = tuple(b for b in BOARD if b)

PHRASES = {
    "WATER": "Please give me some water.",
    "FOOD": "I am hungry.",
    "HELP": "Please help me.",
    "CALL": "Please call my caregiver.",
    "EMERGENCY": "Emergency! I need help now!",
    "MESSAGE": "I want to send a message.",
    "ENTERTAIN": "Please turn on some entertainment.",
    "SPEAK": "I would like to talk.",
    "EXIT": "Goodbye.",
}

DWELL_SETTINGS = (3.0, 4.0, 5.0)

# Eye features computed by eyes.py for every frame, in this order (the calibration model's inputs).
FEATURES = ("iris_x", "iris_y", "open", "yaw", "pitch", "face_x", "face_y", "face_scale")


@dataclass
class Settings:
    user: str = ""                    # preselected user on the home screen
    camera: int = 0
    camera_size: tuple[int, int] = (1280, 720)
    source: str = "webcam"            # webcam | tobii | mouse
    fullscreen: bool = True
    show_camera: bool = True          # live camera behind the board (V toggles)
    calibration_points: int = 9       # 5 or 9
    validation_points: int = 4        # extra points: measure accuracy first, then refine the fit
    settle_s: float = 0.9             # per calibration dot: wait for the eyes to land, then capture
    capture_s: float = 1.5
    dwell_s: float = 3.0
    grace_s: float = 0.3              # gaze may leave a button this long (blinks, jitter)
    stick_px: float = 40.0            # a button keeps the gaze until it is this far outside it
    cooldown_s: float = 1.0
    emergency_blinks: int = 3         # this many blinks ...
    emergency_window_s: float = 2.0   # ... within this many seconds trigger EMERGENCY (0 blinks = off)
    trials_per_setting: int = 3       # experiment: trials for each of 3 s / 4 s / 5 s
    trial_timeout_s: float = 20.0     # experiment: give up on a target after this long
    speak: bool = True                # read the selected phrase aloud
    show_cursor: bool = True


@dataclass
class GazeSample:
    """One reading from any source. x/y are screen pixels, None when there is no usable gaze."""

    t: float                          # time.time() of the camera frame / tracker sample
    x: float | None = None
    y: float | None = None
    face: bool = False
    blink: bool = False
    valid: bool = False               # features are usable (face found, eyes open)
    features: tuple[float, ...] | None = field(default=None, repr=False)  # calibration input
    raw: dict = field(default_factory=dict, repr=False)                   # extra columns to log
