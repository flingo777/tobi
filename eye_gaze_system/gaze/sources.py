"""Team 1 (26BCB0165): gaze input from a webcam, a Tobii eye tracker or the mouse.

Every source gives the app the same thing: `poll()` returns the GazeSample
objects that arrived since the last call. Missing or invalid gaze (no face,
blink, tracker lost the eyes) has x = y = None, never (0, 0).

The webcam source reads and analyses frames in a background thread, so a
slow frame never freezes the interface. It runs Team 2's detector on each
frame, Team 3's calibration model maps the features to pixels, and a One
Euro filter steadies the cursor without adding lag.
"""

from __future__ import annotations

import base64
import math
import threading
import time
from collections import deque

import cv2

from .config import GazeSample

PREVIEW_SIZE = (200, 150)


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al., CHI 2012): smooth while fixating, fast during saccades."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 0.001, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._t is None or t <= self._t:
            self._x, self._dx, self._t = x, 0.0, t
            return x
        dt = t - self._t
        dx = (x - self._x) / dt
        self._dx += self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += self._alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x


class GazeSource:
    needs_calibration = False
    status = "ready"

    def set_mapping(self, model, screen: tuple[int, int]) -> None:
        self.model, self.screen = model, screen

    def poll(self) -> list[GazeSample]:
        raise NotImplementedError

    def preview_png(self) -> str | None:
        """Small camera picture (base64 PNG) for the operator, if the source has one."""
        return None

    def close(self) -> None:
        pass


class MouseSource(GazeSource):
    """The mouse pointer plays the gaze: for demos and testing without a camera."""

    def __init__(self):
        self.pos: tuple[float, float] | None = None

    def push(self, x: float, y: float) -> None:
        self.pos = (x, y)

    def poll(self) -> list[GazeSample]:
        x, y = self.pos if self.pos else (None, None)
        return [GazeSample(time.time(), x, y, face=True, valid=self.pos is not None)]


class WebcamSource(GazeSource):
    needs_calibration = True

    def __init__(self, camera: int = 0, size: tuple[int, int] = (640, 480)):
        from .eyes import EyeTracker  # MediaPipe loads only when the webcam is used

        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam {camera}. Close other apps using the camera "
                               "or try another index with --camera 1.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.tracker = EyeTracker()
        self.model, self.screen = None, (1, 1)
        self.status, self.fps = "starting camera", 0.0
        self._fx, self._fy = OneEuroFilter(), OneEuroFilter()
        self._samples: deque[GazeSample] = deque(maxlen=1000)
        self._lock = threading.Lock()
        self._preview: str | None = None
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        frames, fps_t0, failures = 0, time.time(), 0
        while self._running:
            ok, frame = self.cap.read()
            t = time.time()
            if not ok:
                failures += 1
                self.status = "camera error"
                time.sleep(0.05 if failures < 40 else 0.5)
                continue
            failures = 0
            r = self.tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            x = y = None
            model = self.model
            if r["valid"] and model is not None:
                px, py = model.predict(r["features"])[0]
                w, h = self.screen
                x = self._fx(min(max(float(px), 0.0), w - 1.0), t)
                y = self._fy(min(max(float(py), 0.0), h - 1.0), t)
            elif not r["face"]:
                self._fx.reset()
                self._fy.reset()
            with self._lock:
                self._samples.append(GazeSample(t, x, y, r["face"], r["blink"], r["valid"], r["features"], r["raw"]))

            self.status = ("tracking" if r["valid"] else "eyes closed" if r["blink"]
                           else "eyes not found" if r["face"] else "no face - look at the screen")
            frames += 1
            if t - fps_t0 >= 1.0:
                self.fps, frames, fps_t0 = frames / (t - fps_t0), 0, t
            if frames % 3 == 0:
                self._make_preview(frame)

    def _make_preview(self, frame) -> None:
        img = frame.copy()
        pts = self.tracker.points
        if pts is not None:
            from .eyes import EYE_OUTLINE, IRIS_CENTRES
            for i in EYE_OUTLINE:
                cv2.circle(img, (int(pts[i][0]), int(pts[i][1])), 2, (255, 200, 0), -1)
            for i in IRIS_CENTRES:
                cv2.circle(img, (int(pts[i][0]), int(pts[i][1])), 3, (0, 255, 0), -1)
        img = cv2.resize(cv2.flip(img, 1), PREVIEW_SIZE)
        ok, png = cv2.imencode(".png", img)
        if ok:
            self._preview = base64.b64encode(png.tobytes()).decode("ascii")

    def poll(self) -> list[GazeSample]:
        with self._lock:
            samples = list(self._samples)
            self._samples.clear()
        return samples

    def preview_png(self) -> str | None:
        return self._preview

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
        self.tracker.close()


class TobiiSource(GazeSource):
    """Tobii eye tracker through the Tobii Pro SDK (`pip install tobii-research`).

    The tracker uses its own calibration (Tobii Eye Tracker Manager), so no
    calibration screen is needed. The app must be fullscreen on the display
    the tracker is set up for. The consumer Tobii Eye Tracker 5 is not
    supported by the Pro SDK; it needs the Tobii Stream Engine / Game
    Integration API, which would plug in here the same way.
    """

    def __init__(self):
        try:
            import tobii_research as tr
        except ImportError as err:
            raise RuntimeError("Tobii SDK missing: pip install tobii-research") from err
        found = tr.find_all_eyetrackers()
        if not found:
            raise RuntimeError("No Tobii eye tracker found. Check the USB cable and Tobii Eye Tracker Manager.")
        self._tr, self.tracker = tr, found[0]
        self.screen = (1, 1)
        self.status = f"Tobii {self.tracker.model}"
        self._samples: deque[GazeSample] = deque(maxlen=1000)
        self._lock = threading.Lock()
        self.tracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, self._on_gaze, as_dictionary=True)

    def _on_gaze(self, d: dict) -> None:
        points = [d[f"{eye}_gaze_point_on_display_area"] for eye in ("left", "right")
                  if d[f"{eye}_gaze_point_validity"]]
        t = time.time()
        if points:
            nx = sum(p[0] for p in points) / len(points)
            ny = sum(p[1] for p in points) / len(points)
            w, h = self.screen
            sample = GazeSample(t, nx * w, ny * h, face=True, valid=True,
                                raw={"tobii_x": round(nx, 4), "tobii_y": round(ny, 4)})
        else:
            sample = GazeSample(t, face=True, blink=True)
        with self._lock:
            self._samples.append(sample)

    def poll(self) -> list[GazeSample]:
        with self._lock:
            samples = list(self._samples)
            self._samples.clear()
        return samples

    def close(self) -> None:
        self.tracker.unsubscribe_from(self._tr.EYETRACKER_GAZE_DATA, self._on_gaze)


def open_source(name: str, camera: int = 0, size: tuple[int, int] = (640, 480)) -> GazeSource:
    if name == "webcam":
        return WebcamSource(camera, size)
    if name == "tobii":
        return TobiiSource()
    if name == "mouse":
        return MouseSource()
    raise ValueError(f"unknown source {name!r}")
