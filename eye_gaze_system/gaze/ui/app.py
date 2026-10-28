"""The single application window: home -> calibration -> communication board -> experiment.

Home (operator, mouse/keyboard): choose or type a user, pick the dwell time,
start the board or the experiment. Everything after that is driven by gaze
alone: calibration starts once the face is well placed and advances by itself,
and the board selects by dwell. The live camera stays visible behind the board.

Keys: Esc back/quit · 3/4/5 dwell · P pause · C cursor · V camera · R recalibrate · E experiment ·
      F11 fullscreen · Space stops the EMERGENCY alarm. Mouse mode: hold the left button = eyes closed.
"""

from __future__ import annotations

import math
import random
import re
import time
import tkinter as tk
import tkinter.font as tkfont

import numpy as np

from .. import calibration as cal
from ..config import BOARD, BOARD_BUTTONS, DWELL_SETTINGS, EMERGENCY, PHRASES, Settings
from ..dwell import (BUTTON_SELECTED, DWELL_PROGRESS, GAZE_ENTER, GAZE_LEAVE, BlinkTrigger, DwellDetector,
                     DwellEvent)
from ..recorder import SessionRecorder
from ..sources import GazeSource, MouseSource
from ..speech import say
from .camera_layer import CameraLayer

BG, PANEL, LINE = "#0e0f17", "#161825", "#5b5f7a"
TEXT, MUTED, ACCENT, OK, TARGET, WARN = "#f2f3fa", "#a9adc6", "#7aa7ff", "#7ee0a1", "#ffd479", "#ff8fa3"
FONT = "Helvetica"
USER_RE = re.compile(r"^[A-Za-z0-9_-]{1,20}$")


class App:
    def __init__(self, settings: Settings, source: GazeSource):
        self.settings, self.source = settings, source
        self.root = tk.Tk()
        self.root.title("Eye-Gaze Communication")
        self.root.configure(bg=BG)
        self.root.geometry("1280x800")
        self.root.attributes("-fullscreen", settings.fullscreen)
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.camera = CameraLayer(self.canvas, source, BG)
        self.camera.show_camera = settings.show_camera
        self.screen = None
        self.recorder: SessionRecorder | None = None

        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<ButtonPress-1>", lambda e: self._on_press(True))
        self.canvas.bind("<ButtonRelease-1>", lambda e: self._on_press(False))
        self.root.bind("<Key>", lambda e: self.screen and self.screen.on_key(e))
        self.root.bind("<F11>", lambda e: self.root.attributes(
            "-fullscreen", not self.root.attributes("-fullscreen")))
        self.canvas.bind("<Configure>", lambda e: self.screen and self.screen.on_resize())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.after(100, lambda: self.show(HomeScreen))
        self.root.after(120, self._tick)

    # plumbing

    def size(self) -> tuple[int, int]:
        return self.canvas.winfo_width(), self.canvas.winfo_height()

    def show(self, screen_cls, **kwargs) -> None:
        if self.screen:
            self.screen.close()
        self.canvas.delete("all")
        self.camera.reset()
        self.screen = screen_cls(self, **kwargs)

    def _on_motion(self, e) -> None:
        if isinstance(self.source, MouseSource):
            self.source.push(e.x, e.y)

    def _on_press(self, down: bool) -> None:
        """Mouse mode: holding the left button plays closed eyes, so blinks can be tested."""
        if isinstance(self.source, MouseSource):
            self.source.closed = down

    def _tick(self) -> None:
        samples = self.source.poll()
        if self.screen:
            self.screen.on_samples(samples)
            self.screen.update(time.time())
            self.camera.render(self.screen.tints())
        if self.recorder:
            self.recorder.flush()
        self.root.after(12, self._tick)

    def start_session(self, user_id: str) -> SessionRecorder:
        self.end_session()
        self.recorder = SessionRecorder(user_id, self.settings.source, self.size())
        return self.recorder

    def end_session(self) -> None:
        if self.recorder:
            self.recorder.close()
            print(f"Session saved: {self.recorder.dir}")
            self.recorder = None

    def quit(self) -> None:
        if self.screen:
            self.screen.close()
        self.end_session()
        self.source.close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()

    # drawing helpers

    def text(self, x, y, s, size=18, color=TEXT, weight="normal", shadow=False, **kw):
        """Canvas text; with shadow=True a dark copy behind it keeps it readable over the camera."""
        if shadow:
            self.canvas.create_text(x + 2, y + 2, text=s, fill="#000000", font=(FONT, size, weight), **kw)
        return self.canvas.create_text(x, y, text=s, fill=color, font=(FONT, size, weight), **kw)

    def rounded(self, x0, y0, x1, y1, r=18, **kw):
        """Rounded rectangle (outline only unless fill= is given)."""
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1,
               x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
        kw.setdefault("fill", "")
        return self.canvas.create_polygon(pts, smooth=True, **kw)


class Screen:
    def __init__(self, app: App):
        self.app, self.c = app, app.canvas

    def on_samples(self, samples) -> None:
        pass

    def update(self, now: float) -> None:
        pass

    def tints(self) -> list:
        return []

    def on_key(self, e) -> None:
        pass

    def on_resize(self) -> None:
        pass

    def close(self) -> None:
        pass


def face_advice(raw: dict) -> tuple[str, bool]:
    """Positioning feedback from the latest face measurements: (message, good?)."""
    if not raw:
        return "Looking for your face… sit in front of the camera", False
    scale = raw.get("face_scale", 0)
    if scale < 0.06:
        return "Move a little closer", False
    if scale > 0.17:
        return "Move back a little", False
    if not (0.3 < raw.get("face_x", 0.5) < 0.7 and 0.25 < raw.get("face_y", 0.5) < 0.7):
        return "Move your face to the middle of the picture", False
    if abs(raw.get("yaw", 0)) > 15 or abs(raw.get("pitch", 0)) > 20:
        return "Face the screen straight on", False
    return "Good position", True


# Home


class HomeScreen(Screen):
    def __init__(self, app: App):
        super().__init__(app)
        self.app.end_session()
        self.user = tk.StringVar(value=app.settings.user or self._next_user())
        self.dwell = tk.DoubleVar(value=app.settings.dwell_s)
        self.widgets: list[tk.Widget] = []
        self.app.camera.dim, self.app.camera.eyes = 0.55, True
        self.draw()

    @staticmethod
    def _next_user() -> str:
        taken = set(cal.list_users())
        return next(f"U{i:03d}" for i in range(1, 1000) if f"U{i:03d}" not in taken)

    def _button(self, text, cmd, primary=False):
        b = tk.Button(self.c, text=text, command=cmd, font=(FONT, 14, "bold" if primary else "normal"),
                      bg=ACCENT if primary else "#262a3d", fg=BG if primary else TEXT,
                      activebackground=OK, activeforeground=BG, relief="flat", padx=20, pady=11,
                      cursor="hand2", highlightthickness=0, bd=0)
        self.widgets.append(b)
        return b

    def draw(self) -> None:
        for wdg in self.widgets:
            wdg.destroy()
        self.widgets.clear()
        self.c.delete("all")
        self.app.camera.reset()
        w, h = self.app.size()
        self.panel = (0, 0, min(640, int(w * 0.5)), h)
        x0 = 56
        self.app.text(x0, 90, "Eye-Gaze", 40, weight="bold", anchor="w")
        self.app.text(x0, 140, "Communication", 40, ACCENT, "bold", anchor="w")
        self.app.text(x0, 190, "Look at a word and hold your gaze to say it.", 15, MUTED, anchor="w")

        y = 260
        self.app.text(x0, y, "USER", 11, MUTED, "bold", anchor="w")
        entry = tk.Entry(self.c, textvariable=self.user, font=(FONT, 20), width=14, bg="#1d2031", fg=TEXT,
                         insertbackground=TEXT, relief="flat", highlightthickness=2,
                         highlightcolor=ACCENT, highlightbackground="#2b2f45")
        self.widgets.append(entry)
        self.c.create_window(x0, y + 38, window=entry, anchor="w")
        entry.focus_set()

        users = cal.list_users()
        y += 80
        if users:
            for i, uid in enumerate(users[:8]):
                p = cal.Profile.load(uid)
                label = f"{uid} · {p.accuracy_px:.0f} px" if p else f"{uid} · recalibrate"
                b = tk.Button(self.c, text=label, command=lambda u=uid: self.user.set(u), font=(FONT, 11),
                              bg="#1d2031", fg=MUTED, relief="flat", padx=10, pady=5, cursor="hand2",
                              highlightthickness=0, bd=0, activebackground="#2b2f45", activeforeground=TEXT)
                self.widgets.append(b)
                self.c.create_window(x0 + (i % 3) * 170, y + 6 + (i // 3) * 38, window=b, anchor="w")
            y += 6 + ((min(len(users), 8) - 1) // 3) * 38 + 40

        y += 20
        self.app.text(x0, y, "DWELL TIME", 11, MUTED, "bold", anchor="w")
        for i, d in enumerate(DWELL_SETTINGS):
            r = tk.Radiobutton(self.c, text=f"  {d:g} s  ", variable=self.dwell, value=d, font=(FONT, 15),
                               bg="#1d2031", fg=TEXT, selectcolor="#3a4466", activebackground="#2b2f45",
                               activeforeground=TEXT, highlightthickness=0, indicatoron=False,
                               padx=12, pady=8, relief="flat", bd=0, cursor="hand2")
            self.widgets.append(r)
            self.c.create_window(x0 + i * 100, y + 40, window=r, anchor="w")

        y += 115
        rows = [[("Start board", lambda: self.start(False), True),
                 ("Run experiment", lambda: self.start(True), False)]]
        second = [("Quit", self.app.quit, False)]
        if self.app.source.needs_calibration:
            second.insert(0, ("Recalibrate", lambda: self.start(False, force=True), False))
        rows.append(second)
        for row in rows:
            bx = x0
            for text, cmd, primary in row:
                b = self._button(text, cmd, primary)
                self.c.create_window(bx, y, window=b, anchor="w")
                bx += b.winfo_reqwidth() + 12
            y += 62

        self.msg_item = self.app.text(x0, y + 10, "", 14, WARN, anchor="w")
        self.status_item = self.app.text(x0, h - 70, "", 14, TEXT, anchor="w")
        self.substatus_item = self.app.text(x0, h - 42, "", 12, MUTED, anchor="w")
        self.app.text(w - 30, h - 30, "Enter start · Esc quit · F11 fullscreen", 12, MUTED, anchor="se", shadow=True)

    def tints(self):
        x0, y0, x1, y1 = self.panel
        return [(x0, y0, x1, y1, BG, 0.82)]

    def start(self, experiment: bool, force: bool = False) -> None:
        uid = self.user.get().strip()
        if not USER_RE.match(uid):
            self.c.itemconfig(self.msg_item, text="User ID: letters, digits, - or _ (max 20)")
            return
        self.app.settings.dwell_s = float(self.dwell.get())
        start(self.app, uid, experiment, force)

    def update(self, now: float) -> None:
        s = self.app.source
        if s.needs_calibration:
            advice, good = face_advice(s.last_raw)  # last_raw is empty while no face is found
            self.c.itemconfig(self.status_item, text=("● " if good else "○ ") + advice, fill=OK if good else WARN)
            blinks = s.tracker.blink.count if hasattr(s, "tracker") else 0
            self.c.itemconfig(self.substatus_item, text=f"Camera {s.fps:.0f} fps · {s.status} · {blinks} blinks")
        else:
            self.c.itemconfig(self.status_item, text=f"Input: {self.app.settings.source}", fill=TEXT)
            self.c.itemconfig(self.substatus_item, text=s.status)

    def on_key(self, e) -> None:
        if e.keysym == "Return":
            self.start(False)
        elif e.keysym == "Escape":
            self.app.quit()

    def on_resize(self) -> None:
        self.draw()

    def close(self) -> None:
        for wdg in self.widgets:
            wdg.destroy()


def start(app: App, uid: str, experiment: bool, force: bool = False) -> None:
    """Begin a session: reuse the user's calibration if it fits this screen, else calibrate first."""
    app.start_session(uid)
    board = lambda: app.show(BoardScreen, user_id=uid, experiment=experiment)
    if not app.source.needs_calibration:
        app.source.set_mapping(None, app.size())
        board()
        return
    profile = None if force else cal.Profile.load(uid)
    if profile and tuple(profile.screen) == app.size():
        app.source.set_mapping(profile.model, app.size())
        app.recorder.save_info(calibration={"reused": profile.created, "accuracy_px": round(profile.accuracy_px, 1)})
        board()
    else:
        app.show(CalibrationScreen, user_id=uid, then=board)


# Calibration


class CalibrationScreen(Screen):
    """Positioning guide, then dots (calibration + check dots), then fit, validate and refit."""

    def __init__(self, app: App, user_id: str, then):
        super().__init__(app)
        self.user_id, self.then = user_id, then
        s = app.settings
        w, h = app.size()
        self.queue = ([("calibration", p) for p in cal.target_points(s.calibration_points, w, h)]
                      + [("validation", p) for p in cal.validation_points(w, h)[:s.validation_points]])
        self.done: dict[str, list] = {"calibration": [], "validation": []}
        self.i, self.retries, self.samples = 0, 0, []
        self.state, self.t0, self.good_since = "position", time.time(), None
        self.result = None
        self.app.source.set_mapping(None, (w, h))
        self.app.camera.dim, self.app.camera.eyes = 0.8, True
        self._draw_position()

    # 1. positioning

    def _draw_position(self) -> None:
        w, h = self.app.size()
        self.app.text(w / 2, 70, f"Calibration · {self.user_id}", 26, weight="bold", shadow=True)
        self.app.text(w / 2, 112, "Sit about an arm's length away, face the screen, keep your head still.",
                      16, TEXT, shadow=True)
        rx, ry = h * 0.2, h * 0.27
        self.guide = self.c.create_oval(w / 2 - rx, h / 2 - ry, w / 2 + rx, h / 2 + ry, outline=MUTED,
                                        width=3, dash=(10, 8))
        self.advice = self.app.text(w / 2, h - 120, "", 24, TEXT, "bold", shadow=True)
        self.hint = self.app.text(w / 2, h - 75, "Starts by itself when your position is good · Space = start now",
                                  14, MUTED, shadow=True)

    def tints(self):
        w, h = self.app.size()
        if self.state == "position":
            return [(0, 0, w, 140, BG, 0.6), (0, h - 160, w, h, BG, 0.6)]
        return []

    def update(self, now: float) -> None:
        if self.state == "position":
            advice, good = face_advice(self.app.source.last_raw)
            if good:
                self.good_since = self.good_since or now
                left = 2.0 - (now - self.good_since)
                advice = f"Good, hold still… {math.ceil(max(left, 0))}"
                if left <= 0:
                    self._begin_dots(now)
                    return
            else:
                self.good_since = None
            self.c.itemconfig(self.advice, text=advice, fill=OK if good else WARN)
            self.c.itemconfig(self.guide, outline=OK if good else MUTED)
        elif self.state == "point":
            s = self.app.settings
            phase, (x, y) = self.queue[self.i]
            el = now - self.t0
            k = min(el / s.settle_s, 1.0)
            r = 40 - 28 * k + (2 * math.sin(el * 10) if k >= 1 else 0)
            self.c.coords(self.ring, x - r, y - r, x + r, y + r)
            self.c.itemconfig(self.ring, outline=OK if el >= s.settle_s else ACCENT)
            if el >= s.settle_s + s.capture_s:
                self._finish_point(now)

    # 2. dots

    def _begin_dots(self, now: float) -> None:
        self.app.camera.show_camera = False  # plain background: nothing to distract from the dot
        self._next_point(now)

    def _next_point(self, now: float) -> None:
        self.c.delete("all")
        self.app.camera.reset()
        w, h = self.app.size()
        if self.i >= len(self.queue):
            self._fit()
            return
        phase, (x, y) = self.queue[self.i]
        n_cal = sum(1 for p, _ in self.queue if p == "calibration")
        n = len(self.queue)
        self.c.create_rectangle(0, h - 6, w * self.i / n, h, fill=ACCENT, outline="")
        label = "Follow the dot with your eyes" if phase == "calibration" else "Checking accuracy - keep following"
        self.app.text(w / 2, 36, label, 16, MUTED)
        self.status = self.app.text(w / 2, h - 36, "", 14, WARN)
        self.ring = self.c.create_oval(x - 40, y - 40, x + 40, y + 40, outline=ACCENT, width=4)
        self.c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=TEXT, outline="")
        self.samples, self.t0, self.state = [], now, "point"

    def on_samples(self, samples) -> None:
        rec = self.app.recorder
        pointing = self.state == "point" and self.i < len(self.queue)
        phase, target = self.queue[self.i] if pointing else ("calibration", None)
        start = self.t0 + self.app.settings.settle_s
        for smp in samples:
            if rec:
                rec.sample(smp, phase, f"{target[0]},{target[1]}" if target else "")
            if pointing and smp.valid and smp.features is not None and smp.t >= start:
                self.samples.append(smp.features)

    def _finish_point(self, now: float) -> None:
        phase, target = self.queue[self.i]
        if len(self.samples) >= 10:
            self.done[phase].append((target, np.array(self.samples)))
        elif self.retries < 2:
            self.retries += 1
            self.c.itemconfig(self.status, text="Can't see your eyes - look at the dot")
            self.samples, self.t0 = [], now  # same dot again
            return
        self.i += 1
        self.retries = 0
        self._next_point(now)

    # 3. result

    def _fit(self) -> None:
        w, h = self.app.size()
        self.state = "result"
        try:
            first, _ = cal.fit_calibration(self.done["calibration"])
        except ValueError:
            self.app.text(w / 2, h / 2 - 20, "Calibration failed: your eyes were not visible on enough dots.", 22,
                          WARN)
            self.app.text(w / 2, h / 2 + 30, "Light your face from the front, then press R to retry · Esc = back",
                          16, MUTED)
            return
        # accuracy on the check dots the model never saw, then the final model learns from every dot
        val = cal.validate(first, self.done["validation"]) if self.done["validation"] else {}
        model, loo = cal.fit_calibration(self.done["calibration"] + self.done["validation"])
        self.result = cal.Profile(self.user_id, (w, h), model, loo, val)
        for (target, smp), colour in [(p, TEXT) for p in self.done["calibration"]] + \
                                     [(p, TARGET) for p in self.done["validation"]]:
            px, py = np.median(first.predict(cal.drop_outliers(smp)), axis=0)
            tx, ty = target
            self.c.create_line(tx, ty, px, py, fill=LINE, width=2)
            self.c.create_oval(tx - 9, ty - 9, tx + 9, ty + 9, outline=colour, width=2)
            self.c.create_oval(px - 6, py - 6, px + 6, py + 6, fill=OK, outline="")
        acc = self.result.accuracy_px
        cell = (h - BoardScreen.TOP - 3 * BoardScreen.GAP) / 3
        quality, colour = (("good", OK) if acc < cell / 3 else ("usable", TARGET) if acc < cell / 1.6
                           else ("poor - press R to repeat", WARN))
        y = h * 0.2
        self.app.text(w / 2, y - 38, f"Accuracy {acc:.0f} px", 30, colour, "bold")
        self.app.text(w / 2, y + 2, f"{quality} · board buttons are {cell:.0f} px tall", 15, MUTED)
        self.app.text(w / 2, y + 30, "white/yellow ring = dot (yellow = check dot) · green = where your gaze landed",
                      13, MUTED)
        self.app.text(w / 2, y + 66, "Enter = continue · R = repeat · Esc = back", 17, ACCENT, "bold")

    def on_key(self, e) -> None:
        if e.keysym == "Escape":
            self.app.camera.show_camera = self.app.settings.show_camera
            self.app.show(HomeScreen)
        elif self.state == "position" and e.keysym == "space":
            self._begin_dots(time.time())
        elif self.state == "result" and e.keysym.lower() == "r":
            self.app.show(CalibrationScreen, user_id=self.user_id, then=self.then)
        elif self.state == "result" and e.keysym in ("Return", "space") and self.result:
            self.result.save()
            self.app.source.set_mapping(self.result.model, self.result.screen)
            v = self.result.validation
            self.app.recorder.save_info(calibration={
                "points": len(self.done["calibration"]), "check_points": len(self.done["validation"]),
                "loo_error_px": round(self.result.loo_error_px, 1), "accuracy_px": round(self.result.accuracy_px, 1),
                "precision_px": round(v.get("precision_px", 0.0), 1), "model": self.result.model.design})
            self.app.camera.show_camera = self.app.settings.show_camera
            self.then()

    def close(self) -> None:
        self.app.camera.show_camera = self.app.settings.show_camera


# Board and experiment


class BoardScreen(Screen):
    """3x3 board: 8 words around a clear middle cell that shows the user's face and the blink state.

    Looking at the middle cell never selects anything, so it is also a place to rest the eyes.
    Blinking `emergency_blinks` times within `emergency_window_s` raises the EMERGENCY alarm,
    which keeps sounding until a caregiver presses Space.
    """

    TOP, GAP = 96, 22

    def __init__(self, app: App, user_id: str, experiment: bool = False):
        super().__init__(app)
        s = app.settings
        self.user_id = user_id
        self.detector = DwellDetector({}, s.dwell_s, s.grace_s, s.cooldown_s, s.stick_px)
        self.blinks = BlinkTrigger(s.emergency_blinks, s.emergency_window_s)
        self.gaze: tuple[float, float] | None = None
        self.progress: dict[str, float] = {}
        self.flash_until: dict[str, float] = {}
        self.blink_flash_until = 0.0
        self.eyes_closed = False
        self.face_lost_since: float | None = None
        self.history: list[tuple[str, str]] = []  # (time, word), newest last
        self.last = ""
        self.paused = False
        self.alarm: dict | None = None
        self.exp: dict | None = None
        self.app.camera.dim, self.app.camera.eyes = 0.75, True
        self.layout()
        if experiment:
            self.start_experiment()

    # layout

    def layout(self) -> None:
        self.c.delete("all")
        self.app.camera.reset()
        w, h = self.app.size()
        g, top = self.GAP, self.TOP
        bw, bh = (w - 4 * g) / 3, (h - top - 3 * g) / 3
        size = int(bh / 5.5)  # same size on every button, shrunk until the longest word fits
        while size > 12 and max(tkfont.Font(family=FONT, size=size, weight="bold").measure(b)
                                for b in BOARD_BUTTONS) > 0.85 * bw:
            size -= 2
        self.rects, self.items = {}, {}
        for i, name in enumerate(BOARD):
            r, col = divmod(i, 3)
            x, y = g + col * (bw + g), top + r * (bh + g)
            if name is None:
                self.center = (x, y, bw, bh)
                continue
            self.rects[name] = (x, y, bw, bh)
            self.app.text(x + bw / 2 + 3, y + bh / 2 + 3, name, size, "#000000", "bold")
            self.items[name] = {
                "card": self.app.rounded(x, y, x + bw, y + bh, 22, outline=LINE, width=2),
                "bar": self.c.create_rectangle(x + 14, y + bh - 16, x + 14, y + bh - 8, fill=ACCENT, outline="",
                                               state="hidden"),
                "label": self.app.text(x + bw / 2, y + bh / 2, name, size, TEXT, "bold"),
            }
        self._layout_center()
        self.detector.buttons = self.rects
        self.detector.reset()
        self.progress.clear()
        self.title = self.app.text(g + 4, top * 0.38, "", 22, weight="bold", anchor="w")
        self.info = self.app.text(g + 4, top * 0.74, "", 12, MUTED, anchor="w")
        self.clock = self.app.text(w - g - 4, top * 0.38, "", 18, TEXT, "bold", anchor="e")
        self.status = self.app.text(w - g - 4, top * 0.74, "", 12, MUTED, anchor="e")
        self.cursor = [self.c.create_oval(-50, -50, -40, -40, outline="#000000", width=6),
                       self.c.create_oval(-50, -50, -40, -40, outline=TARGET, width=3),
                       self.c.create_oval(-50, -50, -40, -40, fill=TARGET, outline="")]
        self.overlay: list[int] = []
        self._refresh_header()

    def _layout_center(self) -> None:
        """The clear middle cell: blink-pattern dots on top, eye state at the bottom, warnings in the middle."""
        x, y, bw, bh = self.center
        cx = x + bw / 2
        self.center_frame = self.app.rounded(x, y, x + bw, y + bh, 22, outline=LINE, width=2, dash=(8, 6))
        n = self.app.settings.emergency_blinks
        self.blink_dots = [self.c.create_oval(0, 0, 0, 0, outline=WARN, width=2) for _ in range(n)]
        for i, dot in enumerate(self.blink_dots):
            dx = cx + (i - (n - 1) / 2) * 30
            self.c.coords(dot, dx - 9, y + 26 - 9, dx + 9, y + 26 + 9)
        if n:
            self.app.text(cx, y + 54, f"blink {n}× quickly = EMERGENCY", 12, TEXT, shadow=True)
        self.center_warn = self.app.text(cx, y + bh / 2, "", 16, WARN, "bold", shadow=True, width=bw - 30,
                                         justify="center")
        self.eye_state = self.app.text(cx, y + bh - 22, "", 13, TEXT, "bold", shadow=True)

    def on_resize(self) -> None:
        self.layout()

    def tints(self):
        w, h = self.app.size()
        now = time.time()
        if self.alarm:  # flashing red over everything
            return [(0, 0, w, h, "#d01030", 0.55 if int(now * 2.5) % 2 == 0 else 0.3)]
        out = [(0, 0, w, self.TOP - 8, BG, 0.7)]
        for name, (x, y, bw, bh) in self.rects.items():
            out.append((x, y, x + bw, y + bh, BG, 0.45))
            if self.flash_until.get(name, 0) > now:
                out.append((x, y, x + bw, y + bh, OK, 0.45))
            elif self.progress.get(name):
                p = round(self.progress[name], 2)
                out.append((x, y + bh * (1 - p), x + bw, y + bh, ACCENT, 0.35))
        x, y, bw, bh = self.center
        if self.blink_flash_until > now or self.eyes_closed:
            out.append((x, y, x + bw, y + bh, TARGET, 0.18))
        if self.paused:
            out.append((0, self.TOP - 8, w, h, BG, 0.55))
        return out

    def _refresh_header(self) -> None:
        if self.exp and self.exp["state"] == "done":
            return
        if self.paused:
            title, info = "Paused", "Selections are off · P resumes"
        elif self.exp:
            e = self.exp
            target = e["trials"][e["i"]][1] if e["i"] < len(e["trials"]) else ""
            title = f"Look at  {target}" if target else ""
            info = (f"Experiment · trial {min(e['i'] + 1, len(e['trials']))} of {len(e['trials'])} · "
                    f"dwell {self.detector.dwell_s:g} s · Esc stops")
        else:
            title = f"{self.last}  ·  “{PHRASES[self.last]}”" if self.last else "Look at a word and hold your gaze"
            info = (f"{self.user_id} · dwell {self.detector.dwell_s:g} s  —  3/4/5 dwell · P pause · E experiment · "
                    f"R recalibrate · C cursor · V camera")
        self.c.itemconfig(self.title, text=title, fill=TARGET if self.exp or self.paused else TEXT)
        self.c.itemconfig(self.info, text=info)

    def _paint(self, name: str, progress: float, now: float) -> None:
        x, y, bw, bh = self.rects[name]
        it = self.items[name]
        self.progress[name] = progress
        flashing = self.flash_until.get(name, 0) > now
        is_target = bool(self.exp and self.exp["state"] == "trial" and self.exp["trials"][self.exp["i"]][1] == name)
        outline = OK if flashing else TARGET if is_target else ACCENT if progress > 0 else LINE
        self.c.itemconfig(it["card"], outline=outline, width=6 if (is_target or flashing or progress) else 2)
        self.c.coords(it["bar"], x + 14, y + bh - 16, x + 14 + (bw - 28) * progress, y + bh - 8)
        self.c.itemconfig(it["bar"], state="normal" if progress > 0 else "hidden")

    def _clear_dwell(self, now: float) -> None:
        self.detector.reset()
        for name in self.rects:
            self._paint(name, 0.0, now)

    # gaze and blinks

    def on_samples(self, samples) -> None:
        rec, e = self.app.recorder, self.exp
        mode = "experiment" if e else "free"
        for s in samples:
            target = e["trials"][e["i"]][1] if e and e["state"] == "trial" else ""
            if rec:
                rec.sample(s, mode, target)
            self.eyes_closed = s.blink
            self.face_lost_since = None if s.face else (self.face_lost_since or s.t)
            if s.x is not None:
                self.gaze = (s.x, s.y)
            elif not s.blink:
                self.gaze = None
            if self.alarm:
                continue
            ended, triggered = self.blinks.update(s.blink, s.t)
            if ended:
                self.blink_flash_until = time.time() + 0.25
            if triggered:
                self._emergency(s.t)
                continue
            if self.paused or (e and e["state"] != "trial"):
                continue
            for ev in self.detector.update(s.x, s.y, s.t):
                self._handle(ev, mode, target)
        if self.gaze and self.app.settings.show_cursor and not self.alarm:
            x, y = self.gaze
            for item, r in zip(self.cursor, (24, 24, 5)):
                self.c.coords(item, x - r, y - r, x + r, y + r)
                self.c.tag_raise(item)
        else:
            for item in self.cursor:
                self.c.coords(item, -50, -50, -40, -40)

    def _handle(self, ev, mode: str, target: str) -> None:
        e = self.exp
        if self.app.recorder:
            self.app.recorder.event(ev, self.detector.dwell_s, mode, e["i"] + 1 if e else "", target)
        if ev.type in (GAZE_ENTER, DWELL_PROGRESS):
            if e and ev.type == GAZE_ENTER:
                e["attempts"] += 1
            self._paint(ev.button, ev.progress, ev.t)
        elif ev.type == GAZE_LEAVE:
            self._paint(ev.button, 0.0, ev.t)
        elif ev.type == BUTTON_SELECTED:
            self.flash_until[ev.button] = time.time() + 0.9
            self._paint(ev.button, 0.0, time.time())
            print(f"BUTTON_SELECTED {ev.button}")
            if e:
                self._trial_done(ev.button, timed_out=False)
            else:
                self.last = ev.button
                self.history.append((time.strftime("%H:%M"), ev.button))
                if self.app.settings.speak:
                    say(PHRASES[ev.button])
            self._refresh_header()

    # emergency

    def _emergency(self, t: float) -> None:
        now = time.time()
        print("BUTTON_SELECTED EMERGENCY (blinks)")
        self.alarm = {"next_say": now, "next_bell": now}
        self._clear_dwell(now)
        e = self.exp
        if self.app.recorder:
            self.app.recorder.emergency(t, self.app.settings.emergency_blinks, self.detector.dwell_s,
                                        e["i"] + 1 if e else "")
        self.history.append((time.strftime("%H:%M"), EMERGENCY))
        self.c.itemconfig("all", state="hidden")  # nothing but the alarm on screen
        self.c.itemconfig(self.app.camera.item, state="normal")
        w, h = self.app.size()
        self.overlay = [
            self.app.text(w / 2, h / 2 - 60, "EMERGENCY", 72, TEXT, "bold", shadow=True),
            self.app.text(w / 2, h / 2 + 20, f"“{PHRASES[EMERGENCY]}”", 26, TEXT, shadow=True),
            self.app.text(w / 2, h / 2 + 90, "Caregiver: press Space to stop the alarm", 18, TARGET, "bold",
                          shadow=True),
        ]

    def _stop_alarm(self) -> None:
        self.alarm = None
        self.layout()
        e = self.exp
        if e and e["state"] in ("trial", "pause"):  # repeat the interrupted trial
            e["state"], e["until"] = "pause", time.time() + 1.5
        self._refresh_header()

    def update(self, now: float) -> None:
        src = self.app.source
        self.c.itemconfig(self.clock, text=time.strftime("%H:%M"))
        self._show_history()
        self._update_center(now)
        if self.alarm:
            if now >= self.alarm["next_bell"]:
                self.app.root.bell()
                self.alarm["next_bell"] = now + 0.7
            if now >= self.alarm["next_say"] and self.app.settings.speak:
                say(PHRASES[EMERGENCY])
                self.alarm["next_say"] = now + 5.0
            return
        for name, until in list(self.flash_until.items()):
            if until <= now:
                del self.flash_until[name]
                self._paint(name, 0.0, now)
        e = self.exp
        if not e:
            return
        if e["state"] == "pause" and now >= e["until"]:
            e["state"], e["t0"], e["attempts"] = "trial", now, 0
            self._clear_dwell(now)
            self._refresh_header()
        elif e["state"] == "trial" and now - e["t0"] > self.app.settings.trial_timeout_s:
            d = self.detector
            if d.current is not None:  # close the unfinished attempt so it is logged
                target = e["trials"][e["i"]][1]
                self._handle(DwellEvent(GAZE_LEAVE, d.current, now - d.start_t, now), "experiment", target)
                d.reset()
            self._trial_done("", timed_out=True)

    def _show_history(self) -> None:
        """Recent messages, newest first, as many as fit beside the key hints."""
        for n in (4, 3, 2, 1, 0):
            text = "  ·  ".join(f"{t} {w}" for t, w in self.history[-n:][::-1]) if n else ""
            self.c.itemconfig(self.status, text=text)
            left, right = self.c.bbox(self.info), self.c.bbox(self.status)
            if not text or not left or not right or right[0] > left[2] + 30:
                return

    def _update_center(self, now: float) -> None:
        pending = self.blinks.pending
        for i, dot in enumerate(self.blink_dots):
            self.c.itemconfig(dot, fill=WARN if i < pending else "")
        lost = self.face_lost_since is not None and now - self.face_lost_since > 1.5
        needs_face = self.app.source.needs_calibration
        self.c.itemconfig(self.center_warn, text="Can't see your face\nlook at the screen" if lost and needs_face else "")
        state = "eyes closed" if self.eyes_closed else "blink" if self.blink_flash_until > now else "eyes open"
        src = self.app.source
        fps = f"  ·  {src.fps:.0f} fps" if getattr(src, "fps", 0) else ""
        self.c.itemconfig(self.eye_state, text=f"{state}  ·  {self.blinks.total} blinks{fps}",
                          fill=TARGET if state != "eyes open" else TEXT)
        self.c.itemconfig(self.center_frame, outline=TARGET if self.blink_flash_until > now else LINE)

    # experiment

    def start_experiment(self) -> None:
        reps = self.app.settings.trials_per_setting
        blocks = list(DWELL_SETTINGS)
        random.shuffle(blocks)
        trials, prev = [], None
        for d in blocks:
            for _ in range(reps):
                target = random.choice([b for b in BOARD_BUTTONS if b != prev])
                trials.append((d, target))
                prev = target
        self.exp = {"trials": trials, "i": 0, "state": "pause", "until": time.time() + 2.0,
                    "results": [], "attempts": 0, "t0": 0.0}
        self.detector.set_dwell(trials[0][0])
        self._refresh_header()

    def _trial_done(self, selected: str, timed_out: bool) -> None:
        e = self.exp
        dwell, target = e["trials"][e["i"]]
        took = time.time() - e["t0"]
        e["results"].append((selected == target, took))
        if self.app.recorder:
            self.app.recorder.trial(e["i"] + 1, dwell, target, selected, took, e["attempts"], timed_out)
        e["i"] += 1
        if e["i"] >= len(e["trials"]):
            self._finish_experiment()
            return
        next_dwell = e["trials"][e["i"]][0]
        if next_dwell != self.detector.dwell_s:
            self.detector.set_dwell(next_dwell)
        e["state"], e["until"] = "pause", time.time() + (1.0 if timed_out else 1.2)
        self._refresh_header()

    def _finish_experiment(self) -> None:
        e = self.exp
        e["state"] = "done"
        ok = [t for c, t in e["results"] if c]
        acc = 100 * len(ok) / len(e["results"])
        summary = {"trials": len(e["results"]), "correct": len(ok), "accuracy_pct": round(acc, 1),
                   "mean_selection_time_s": round(sum(ok) / len(ok), 2) if ok else None}
        if self.app.recorder:
            self.app.recorder.save_info(experiment=summary)
        w, h = self.app.size()
        self.app.rounded(w / 2 - 340, h / 2 - 140, w / 2 + 340, h / 2 + 140, 26, fill=PANEL, outline=OK, width=3)
        self.app.text(w / 2, h / 2 - 78, "Experiment complete", 28, weight="bold")
        self.app.text(w / 2, h / 2 - 20, f"Accuracy {acc:.0f}%  ({len(ok)} of {len(e['results'])})", 21)
        self.app.text(w / 2, h / 2 + 22, f"Mean selection time {summary['mean_selection_time_s'] or 0:.1f} s", 21)
        self.app.text(w / 2, h / 2 + 88, "Enter = back to the board · Esc = home", 15, ACCENT)
        self.c.itemconfig(self.title, text="")
        self.c.itemconfig(self.info, text="")
        print(f"Experiment: {summary}")

    def on_key(self, e) -> None:
        key = e.keysym
        if self.alarm:
            if key in ("space", "Return", "Escape"):
                self._stop_alarm()
            return
        if key == "Escape":
            if self.exp and self.exp["state"] != "done":
                self.exp = None  # stop the experiment, stay on the board
                self.detector.set_dwell(self.app.settings.dwell_s)
                self.layout()
            else:
                self.app.show(HomeScreen)
        elif self.exp and self.exp["state"] == "done" and key == "Return":
            self.exp = None
            self.detector.set_dwell(self.app.settings.dwell_s)
            self.layout()
        elif key.lower() == "p":
            self.paused = not self.paused
            self._clear_dwell(time.time())
            self._refresh_header()
        elif self.exp:
            return
        elif key in ("3", "4", "5"):
            self.app.settings.dwell_s = float(key)
            self.detector.set_dwell(float(key))
            self._refresh_header()
        elif key.lower() == "c":
            self.app.settings.show_cursor = not self.app.settings.show_cursor
        elif key.lower() == "v":
            self.app.settings.show_camera = not self.app.settings.show_camera
            self.app.camera.show_camera = self.app.settings.show_camera
        elif key.lower() == "r" and self.app.source.needs_calibration:
            uid = self.user_id
            self.app.show(CalibrationScreen, user_id=uid,
                          then=lambda: self.app.show(BoardScreen, user_id=uid))
        elif key.lower() == "e":
            self.layout()
            self.start_experiment()
