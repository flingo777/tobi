"""Eye-gaze communication system (Batch 1).

    python run.py                      # the app (webcam): user -> calibration -> board
    python run.py --experiment         # go straight to the 3/4/5 s experiment after calibration
    python run.py --source mouse       # no camera: the mouse plays the gaze, holding the button = a blink
    python run.py --source tobii       # Tobii Pro SDK tracker
    python run.py check                # test camera + eye detection for a few seconds
    python run.py evaluate             # build the final dataset, charts and report
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "2")  # quieten MediaPipe's start-up logging
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from gaze.config import DWELL_SETTINGS, Settings  # noqa: E402


def check(settings: Settings, seconds: float) -> None:
    from gaze.sources import WebcamSource

    src = WebcamSource(settings.camera, settings.camera_size)
    print(f"Look at the screen for {seconds:.0f} s...")
    samples, end = [], time.time() + seconds
    while time.time() < end:
        time.sleep(0.2)
        samples += src.poll()
    src.close()
    n = len(samples)
    if not n:
        print("No frames received from the camera.")
        return
    pct = lambda attr: 100 * sum(getattr(s, attr) for s in samples) / n
    blinks = sum(1 for a, b in zip(samples, samples[1:]) if b.blink and not a.blink)
    print(f"frames {n} ({n / seconds:.0f} fps) · face {pct('face'):.0f}% · usable gaze {pct('valid'):.0f}% "
          f"· blinks {blinks}")
    print("OK" if pct("valid") > 80 else "Tracking is weak: face the camera, light your face from the front.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="app", choices=("app", "check", "evaluate"))
    ap.add_argument("--source", choices=("webcam", "tobii", "mouse"), default="webcam")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--user", default="", help="preselect this user ID")
    ap.add_argument("--dwell", type=float, choices=DWELL_SETTINGS, default=3.0)
    ap.add_argument("--points", type=int, choices=(5, 9), default=9, help="calibration points")
    ap.add_argument("--experiment", action="store_true", help="start the experiment right away (needs --user)")
    ap.add_argument("--trials", type=int, default=3, help="experiment trials per dwell time")
    ap.add_argument("--blinks", type=int, default=3, help="quick blinks that trigger EMERGENCY (0 = off)")
    ap.add_argument("--blink-window", type=float, default=2.0, help="seconds those blinks must fall within")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--seconds", type=float, default=8, help="duration of `check`")
    args = ap.parse_args()

    settings = Settings(user=args.user, camera=args.camera, source=args.source, fullscreen=not args.windowed,
                        calibration_points=args.points, dwell_s=args.dwell, trials_per_setting=args.trials,
                        speak=not args.no_speech, emergency_blinks=args.blinks,
                        emergency_window_s=args.blink_window)
    if args.command == "evaluate":
        from gaze.evaluate import run
        print(run())
        return
    if args.command == "check":
        check(settings, args.seconds)
        return

    from gaze.sources import open_source
    from gaze.ui.app import App, start

    try:
        source = open_source(args.source, args.camera, settings.camera_size)
    except RuntimeError as err:
        sys.exit(str(err))
    app = App(settings, source)
    if args.experiment and args.user:
        app.root.after(300, lambda: start(app, args.user, experiment=True))
    app.run()


if __name__ == "__main__":
    main()
