"""Live demo of the Face & Eye Detection module.

    python scripts/run_live.py                       # webcam 0, MediaPipe
    python scripts/run_live.py --backend haar        # classical baseline
    python scripts/run_live.py --user U01 --record   # log CSV for Team 5
    python scripts/run_live.py --video clip.mp4      # replay a recording

Keys:  q/Esc quit   r start/stop recording   m toggle face mesh   s screenshot
       f toggle fullscreen   (the window can also be resized by dragging)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

# OpenCV's bundled Qt has no Wayland plugin and ships no fonts: use X11 (XWayland),
# and point Qt at the system fonts (cv2 overwrites this variable on import).
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2  # noqa: E402

for _fonts in ("/usr/share/fonts/TTF", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts"):
    if os.path.isdir(_fonts):
        os.environ["QT_QPA_FONTDIR"] = _fonts
        break

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eye_detection import EyeDetector  # noqa: E402
from eye_detection.camera import FrameSource  # noqa: E402
from eye_detection.recorder import FeatureRecorder  # noqa: E402
from eye_detection.visualize import draw_detections, draw_hud  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="video file instead of the webcam")
    ap.add_argument("--backend", choices=("mediapipe", "haar"), default="mediapipe")
    ap.add_argument("--user", default="U00", help="user ID written to the CSV")
    ap.add_argument("--record", action="store_true", help="start recording immediately")
    ap.add_argument("--out", default=str(ROOT / "data"), help="CSV output folder")
    ap.add_argument("--blink-threshold", type=float, default=0.18)
    ap.add_argument("--adaptive-blink", action="store_true", help="per-user EAR threshold")
    ap.add_argument("--clahe", action="store_true", help="contrast enhancement for dim light")
    ap.add_argument("--smoothing", type=float, default=0.3)
    ap.add_argument("--mirror", action="store_true", help="mirror the display (data is unaffected)")
    ap.add_argument("--display-width", type=int, default=1280, help="window width in pixels")
    ap.add_argument("--fullscreen", action="store_true", help="start in fullscreen (toggle with f)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    ap.add_argument("--headless", action="store_true", help="no window (e.g. batch-process a video)")
    args = ap.parse_args()

    source = FrameSource(args.video if args.video else args.camera)
    detector = EyeDetector(backend=args.backend, blink_threshold=args.blink_threshold,
                           adaptive_blink=args.adaptive_blink, clahe=args.clahe,
                           smoothing=args.smoothing)
    recorder = FeatureRecorder(args.out, args.user) if args.record else None
    ear_history: deque[float] = deque(maxlen=200)
    show_mesh = False
    fps, last = 0.0, time.perf_counter()
    window = "Eye Detection - 26BCE0341"
    fullscreen = args.fullscreen
    if not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        if fullscreen:
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    print(f"Camera resolution: {int(source.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(source.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    try:
        for frame in source:
            features = detector.process(frame)
            if recorder:
                recorder.write(features)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now

            if features.left and features.right and features.left.ear is not None:
                ear_history.append((features.left.ear + features.right.ear) / 2)

            if args.max_frames and frame.frame_id >= args.max_frames:
                break
            if args.headless:
                continue

            view = frame.image.copy()
            draw_detections(view, features, show_mesh)
            if args.mirror:
                view = cv2.flip(view, 1)
            # Scale up before drawing the HUD so its text stays sharp at the larger size.
            scale = args.display_width / view.shape[1]
            if abs(scale - 1) > 0.01:
                view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            draw_hud(view, features, fps, detector.blink.blink_count, detector.blink.threshold,
                     recorder is not None, ear_history)
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if key == ord("m"):
                show_mesh = not show_mesh
            if key == ord("r"):
                if recorder:
                    recorder.close()
                    print(f"Saved {recorder.rows} rows -> {recorder.path}")
                    recorder = None
                else:
                    recorder = FeatureRecorder(args.out, args.user)
                    print(f"Recording -> {recorder.path}")
            if key == ord("s"):
                shots = ROOT / "reports" / "screenshots"
                shots.mkdir(parents=True, exist_ok=True)
                path = shots / f"{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(path), view)
                print(f"Screenshot -> {path}")
    finally:
        if recorder:
            recorder.close()
            print(f"Saved {recorder.rows} rows -> {recorder.path}")
        detector.close()
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
