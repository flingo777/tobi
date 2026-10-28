"""Load each team's module straight from its own folder in this repository.

Nothing is copied: every team keeps owning its code, and this file only makes
it importable (some folder and file names contain spaces).

    eye_detection   Team 2  26BCE0341   Face & Eye Detection
    calibration     Team 3  26BME0222   Calibration & Gaze Mapping
    dwell_selection Team 4  26BIT0206   Dwell detection core (no GUI)
    dwell_gui()     Team 4  26BIT0206   Communication board GUI (needs Tkinter)

Team 1 (26BCB0165, Camera & Tobii Input) has not posted a module yet. Team 2's
FrameSource stands in for the webcam, and Team 4's TobiiGazeSource placeholder
is where the Tobii code will go.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

TEAM2_DIR = REPO / "26BCE0341"
TEAM3_FILE = REPO / "26BME0222_calibration screen" / "calibration screen mdp.py"
TEAM4_DIR = REPO / "26BIT0206_Button selection"
TEAM5_DIR = REPO / "26BIT0140_GAZE_Project"

for _d in (TEAM2_DIR, TEAM4_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import eye_detection  # noqa: E402  (Team 2)
import dwell_selection  # noqa: E402  (Team 4 core)


def _load_file(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def calibration():
    """Team 3's module, with its profiles and CSV logs redirected to integrated_system/data/."""
    module = _load_file("team3_calibration", TEAM3_FILE)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    module.HERE = str(DATA_DIR)
    module.PROFILE_DIR = str(DATA_DIR / "profiles")
    return module


def dwell_gui():
    """Team 4's GUI module (imported lazily because it needs Tkinter)."""
    return importlib.import_module("dwell_gui")
