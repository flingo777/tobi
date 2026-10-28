"""The single application window: home -> calibration -> communication board -> experiment.

Home screen (operator, mouse/keyboard): choose or type a user, pick the dwell
time, start the board or the experiment. Everything after that is driven by
gaze alone. Calibration advances by itself, and the board selects by dwell.

Keys: Esc = back / quit, 3/4/5 = dwell time, C = cursor on/off, E = experiment,
F11 = fullscreen.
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
from ..config import BUTTONS, DWELL_SETTINGS, PHRASES, Settings
from ..dwell import BUTTON_SELECTED, DWELL_PROGRESS, GAZE_ENTER, GAZE_LEAVE, DwellDetector, DwellEvent
from ..recorder import SessionRecorder
from ..sources import GazeSource, MouseSource
from ..speech import say

BG, CARD, CARD_ON, LINE = "#11111b", "#1e1e2e", "#2a2b3d", "#45475a"
TEXT, MUTED, ACCENT, OK, TARGET, WARN = "#e6e6f0", "#9399b2", "#89b4fa", "#a6e3a1", "#f9e2af", "#f38ba8"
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
        self.screen = None
        self.recorder: SessionRecorder | None = None
        self._preview_img = None
        self._last_preview = 0.0

        self.canvas.bind("<Motion>", self._on_motion)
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
        self.screen = screen_cls(self, **kwargs)

    def _on_motion(self, e) -> None:
        if isinstance(self.source, MouseSource):
            self.source.push(e.x, e.y)

    def _tick(self) -> None:
        samples = self.source.poll()
        if self.screen:
            self.screen.on_samples(samples)
            self.screen.update(time.time())
        if self.recorder:
            self.recorder.flush()
        self.root.after(16, self._tick)

    def camera_preview(self) -> tk.PhotoImage | None:
        """Latest camera thumbnail (refreshed ~8 times per second), or None."""
        now = time.time()
        if now - self._last_preview > 0.12:
            png = self.source.preview_png()
            if png:
                self._preview_img = tk.PhotoImage(data=png)
            self._last_preview = now
        return self._preview_img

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

    def text(self, x, y, s, size=18, color=TEXT, weight="normal", **kw):
        return self.canvas.create_text(x, y, text=s, fill=color, font=(FONT, size, weight), **kw)


class Screen:
    def __init__(self, app: App):
        self.app, self.c = app, app.canvas

    def on_samples(self, samples) -> None:
        pass

    def update(self, now: float) -> None:
        pass

    def on_key(self, e) -> None:
        pass

    def on_resize(self) -> None:
        pass

    def close(self) -> None:
        pass


# Home


class HomeScreen(Screen):
    def __init__(self, app: App):
        super().__init__(app)
        self.app.end_session()
        self.user = tk.StringVar(value=app.settings.user or self._next_user())
        self.dwell = tk.DoubleVar(value=app.settings.dwell_s)
        self.message = ""
        self.widgets: list[tk.Widget] = []
        self.draw()

    @staticmethod
    def _next_user() -> str:
        taken = set(cal.list_users())
        return next(f"U{i:03d}" for i in range(1, 1000) if f"U{i:03d}" not in taken)

    def _button(self, text, cmd, primary=False):
        b = tk.Button(self.c, text=text, command=cmd, font=(FONT, 14, "bold" if primary else "normal"),
                      bg=ACCENT if primary else CARD_ON, fg=BG if primary else TEXT, activebackground=OK,
                      relief="flat", padx=18, pady=10, cursor="hand2", highlightthickness=0, bd=0)
        self.widgets.append(b)
        return b

    def draw(self) -> None:
        for wdg in self.widgets:
            wdg.destroy()
        self.widgets.clear()
        self.c.delete("all")
        w, h = self.app.size()
        x0 = max(60, w // 2 - 420)
        self.app.text(x0, 80, "Eye-Gaze Communication", 34, weight="bold", anchor="w")
        self.app.text(x0, 126, "Batch 1 · look at a word for a few seconds to say it", 15, MUTED, anchor="w")

        y = 190
        self.app.text(x0, y, "User", 15, MUTED, anchor="w")
        entry = tk.Entry(self.c, textvariable=self.user, font=(FONT, 18), width=12, bg=CARD, fg=TEXT,
                         insertbackground=TEXT, relief="flat", highlightthickness=1,
                         highlightcolor=ACCENT, highlightbackground=LINE)
        self.widgets.append(entry)
        self.c.create_window(x0 + 90, y, window=entry, anchor="w")
        entry.focus_set()

        users = cal.list_users()
        if users:
            self.app.text(x0, y + 50, "Saved users", 13, MUTED, anchor="w")
            for i, uid in enumerate(users[:12]):
                p = cal.Profile.load(uid)
                label = f"{uid}  ·  {p.accuracy_px:.0f} px" if p else uid
                b = tk.Button(self.c, text=label, command=lambda u=uid: self.user.set(u), font=(FONT, 12),
                              bg=CARD, fg=TEXT, relief="flat", padx=10, pady=4, cursor="hand2",
                              highlightthickness=0, bd=0, activebackground=CARD_ON)
                self.widgets.append(b)
                self.c.create_window(x0 + (i % 4) * 190, y + 85 + (i // 4) * 40, window=b, anchor="w")
            y += 85 + ((min(len(users), 12) - 1) // 4) * 40 + 30
        else:
            y += 40

        y += 40
        self.app.text(x0, y, "Dwell time", 15, MUTED, anchor="w")
        for i, d in enumerate(DWELL_SETTINGS):
            r = tk.Radiobutton(self.c, text=f"{d:g} s", variable=self.dwell, value=d, font=(FONT, 14),
                               bg=BG, fg=TEXT, selectcolor=CARD_ON, activebackground=BG,
                               activeforeground=TEXT, highlightthickness=0, indicatoron=False,
                               padx=14, pady=6, relief="flat", bd=0)
            self.widgets.append(r)
            self.c.create_window(x0 + 130 + i * 80, y, window=r, anchor="w")

        y += 70
        buttons = [("Start board", lambda: self.start(False), True),
                   ("Run experiment", lambda: self.start(True), False)]
        if self.app.source.needs_calibration:
            buttons.append(("Recalibrate", lambda: self.start(False, force=True), False))
        buttons.append(("Quit", self.app.quit, False))
        bx = x0
        for text, cmd, primary in buttons:
            b = self._button(text, cmd, primary)
            self.c.create_window(bx, y, window=b, anchor="w")
            bx += b.winfo_reqwidth() + 14

        self.msg_item = self.app.text(x0, y + 60, self.message, 14, WARN, anchor="w")
        self.status_item = self.app.text(x0, h - 40, "", 13, MUTED, anchor="w")
        self.preview_item = self.c.create_image(w - 30, h - 30, anchor="se")
        self.app.text(w - 30, 30, "Enter = start · Esc = quit · F11 = fullscreen", 12, MUTED, anchor="ne")

    def start(self, experiment: bool, force: bool = False) -> None:
        uid = self.user.get().strip()
        if not USER_RE.match(uid):
            self.c.itemconfig(self.msg_item, text="User ID: letters, digits, - or _ (max 20)")
            return
        self.app.settings.dwell_s = float(self.dwell.get())
        start(self.app, uid, experiment, force)

    def update(self, now: float) -> None:
        s = self.app.source
        fps = f" · {s.fps:.0f} fps" if getattr(s, "fps", 0) else ""
        self.c.itemconfig(self.status_item, text=f"Input: {self.app.settings.source} · {s.status}{fps}")
        img = self.app.camera_preview()
        if img is not None:
            self.c.itemconfig(self.preview_item, image=img)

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
    """Shows each dot, waits for the eyes to land, collects features, then fits and validates."""

    def __init__(self, app: App, user_id: str, then):
        super().__init__(app)
        self.user_id, self.then = user_id, then
        s = app.settings
        w, h = app.size()
        self.queue = ([("calibration", p) for p in cal.target_points(s.calibration_points, w, h)]
                      + [("validation", p) for p in cal.validation_points(w, h)[:s.validation_points]])
        self.done: dict[str, list] = {"calibration": [], "validation": []}
        self.i, self.retries, self.samples = 0, 0, []
        self.state, self.t0 = "intro", time.time()
        self.result = None
        self.app.source.set_mapping(None, (w, h))
        self._draw_intro()

    def _draw_intro(self) -> None:
        w, h = self.app.size()
        self.c.delete("all")
        self.app.text(w / 2, h / 2 - 60, f"Calibration for {self.user_id}", 30, weight="bold")
        self.app.text(w / 2, h / 2, "Keep your head still and follow the dot with your eyes.", 20)
        secs = len(self.queue) * (self.app.settings.settle_s + self.app.settings.capture_s)
        self.app.text(w / 2, h / 2 + 40, f"{len(self.queue)} dots, about {secs:.0f} seconds.", 16, MUTED)
        self.countdown = self.app.text(w / 2, h / 2 + 110, "", 22, ACCENT)
        self.status = self.app.text(w / 2, h - 40, "", 14, MUTED)

    def update(self, now: float) -> None:
        s = self.app.settings
        if self.state == "intro":
            left = 3.0 - (now - self.t0)
            self.c.itemconfig(self.countdown, text=f"Starting in {math.ceil(max(left, 0))}")
            self.c.itemconfig(self.status, text=f"Camera: {self.app.source.status}")
            if left <= 0:
                self._next_point(now)
        elif self.state == "point":
            phase, (x, y) = self.queue[self.i]
            el = now - self.t0
            k = min(el / s.settle_s, 1.0)
            r = 36 - 24 * k + (2 * np.sin(el * 12) if k >= 1 else 0)
            self.c.coords(self.ring, x - r, y - r, x + r, y + r)
            self.c.itemconfig(self.ring, outline=OK if el >= s.settle_s else ACCENT)
            self.c.itemconfig(self.status, text=f"Camera: {self.app.source.status}")
            if el >= s.settle_s + s.capture_s:
                self._finish_point(now)

    def _next_point(self, now: float) -> None:
        self.c.delete("all")
        w, h = self.app.size()
        if self.i >= len(self.queue):
            self._fit()
            return
        phase, (x, y) = self.queue[self.i]
        n_cal = sum(1 for p, _ in self.queue if p == "calibration")
        label = (f"Point {self.i + 1} of {n_cal}" if phase == "calibration"
                 else f"Checking accuracy {self.i - n_cal + 1} of {len(self.queue) - n_cal}")
        self.app.text(w / 2, 40, label, 16, MUTED)
        self.status = self.app.text(w / 2, h - 40, "", 14, MUTED)
        self.ring = self.c.create_oval(x - 36, y - 36, x + 36, y + 36, outline=ACCENT, width=4)
        self.c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=TEXT, outline="")
        self.samples, self.t0, self.state = [], now, "point"

    def on_samples(self, samples) -> None:
        rec = self.app.recorder
        phase, target = (self.queue[self.i] if self.state == "point" and self.i < len(self.queue)
                         else ("calibration", None))
        capturing = self.state == "point" and time.time() - self.t0 >= self.app.settings.settle_s
        for smp in samples:
            if rec:
                rec.sample(smp, phase, f"{target[0]},{target[1]}" if target else "")
            if capturing and smp.valid and smp.features is not None and smp.t >= self.t0 + self.app.settings.settle_s:
                self.samples.append(smp.features)

    def _finish_point(self, now: float) -> None:
        phase, target = self.queue[self.i]
        if len(self.samples) >= 8:
            self.done[phase].append((target, np.array(self.samples)))
        elif self.retries < 2:
            self.retries += 1
            self.c.itemconfig(self.status, text="Can't see your eyes - look at the dot", fill=WARN)
            self.samples, self.t0 = [], now  # same dot again
            return
        self.i += 1
        self.retries = 0
        self._next_point(now)

    def _fit(self) -> None:
        w, h = self.app.size()
        self.state = "result"
        try:
            model, loo = cal.fit_calibration(self.done["calibration"])
        except ValueError:
            self.result = None
            self.app.text(w / 2, h / 2 - 20, "Calibration failed: the eyes were not visible on enough dots.", 22, WARN)
            self.app.text(w / 2, h / 2 + 30, "Face the camera in even light, then press R to retry · Esc = back", 16, MUTED)
            return
        val = cal.validate(model, self.done["validation"]) if self.done["validation"] else {}
        self.result = cal.Profile(self.user_id, (w, h), model, loo, val)
        acc = self.result.accuracy_px
        for target, smp in self.done["calibration"] + self.done["validation"]:
            px, py = np.median(model.predict(smp), axis=0)
            tx, ty = target
            self.c.create_line(tx, ty, px, py, fill=LINE, width=2)
            self.c.create_oval(tx - 8, ty - 8, tx + 8, ty + 8, outline=TEXT, width=2)
            self.c.create_oval(px - 6, py - 6, px + 6, py + 6, fill=OK, outline="")
        cell = (h - BoardScreen.TOP - 3 * BoardScreen.GAP) / 3
        quality = "good" if acc < cell / 4 else "usable" if acc < cell / 2 else "poor - consider repeating"
        y = h * 0.2  # between the top row of dots and the validation dots
        self.app.text(w / 2, y - 35, f"Accuracy {acc:.0f} px ({quality})", 28, weight="bold")
        self.app.text(w / 2, y + 5, f"Board buttons are {cell:.0f} px tall. "
                      f"White = dot, green = where the gaze landed.", 14, MUTED)
        self.app.text(w / 2, y + 40, "Enter = continue · R = repeat · Esc = back", 16, ACCENT)

    def on_key(self, e) -> None:
        if e.keysym == "Escape":
            self.app.show(HomeScreen)
        elif self.state == "result" and e.keysym.lower() == "r":
            self.app.show(CalibrationScreen, user_id=self.user_id, then=self.then)
        elif self.state == "result" and e.keysym in ("Return", "space") and self.result:
            self.result.save()
            self.app.source.set_mapping(self.result.model, self.result.screen)
            v = self.result.validation
            self.app.recorder.save_info(calibration={
                "points": len(self.done["calibration"]), "loo_error_px": round(self.result.loo_error_px, 1),
                "accuracy_px": round(self.result.accuracy_px, 1),
                "precision_px": round(v.get("precision_px", 0.0), 1), "model": self.result.model.design})
            self.then()


# Board and experiment


class BoardScreen(Screen):
    TOP, GAP = 90, 18

    def __init__(self, app: App, user_id: str, experiment: bool = False):
        super().__init__(app)
        s = app.settings
        self.user_id = user_id
        self.detector = DwellDetector({}, s.dwell_s, s.grace_s, s.cooldown_s)
        self.gaze: tuple[float, float] | None = None
        self.flash_until: dict[str, float] = {}
        self.last = ""
        self.exp: dict | None = None
        self.layout()
        if experiment:
            self.start_experiment()

    # layout

    def layout(self) -> None:
        self.c.delete("all")
        w, h = self.app.size()
        g, top = self.GAP, self.TOP
        bw, bh = (w - 4 * g) / 3, (h - top - 3 * g) / 3
        size = int(bh / 6)  # same size on every button, shrunk until the longest word fits
        while size > 12 and max(tkfont.Font(family=FONT, size=size, weight="bold").measure(b)
                                for b in BUTTONS) > 0.85 * bw:
            size -= 2
        self.rects, self.items = {}, {}
        for i, name in enumerate(BUTTONS):
            r, col = divmod(i, 3)
            x, y = g + col * (bw + g), top + r * (bh + g)
            self.rects[name] = (x, y, bw, bh)
            self.items[name] = {
                "card": self.c.create_rectangle(x, y, x + bw, y + bh, fill=CARD, outline=LINE, width=3),
                "fill": self.c.create_rectangle(x, y + bh, x + bw, y + bh, fill=CARD_ON, outline=""),
                "label": self.app.text(x + bw / 2, y + bh / 2, name, size, weight="bold"),
            }
        self.detector.buttons = self.rects
        self.detector.reset()
        self.title = self.app.text(g, top * 0.36, "", 20, weight="bold", anchor="w")
        self.info = self.app.text(g, top * 0.74, "", 12, MUTED, anchor="w")
        self.cursor = self.c.create_oval(-20, -20, -20, -20, fill=WARN, outline=BG, width=2)
        self.overlay: list[int] = []
        self._refresh_header()

    def on_resize(self) -> None:
        self.layout()

    def _refresh_header(self) -> None:
        if self.exp and self.exp["state"] == "done":
            return
        if self.exp:
            e = self.exp
            target = e["trials"][e["i"]][1] if e["i"] < len(e["trials"]) else ""
            title = f"Look at  {target}" if target else ""
            info = f"Experiment · trial {min(e['i'] + 1, len(e['trials']))}/{len(e['trials'])} · dwell {self.detector.dwell_s:g} s"
        else:
            title = f"{self.last}  -  “{PHRASES[self.last]}”" if self.last else "Look at a word and hold your gaze"
            info = f"{self.user_id} · dwell {self.detector.dwell_s:g} s · 3/4/5 dwell · E experiment · C cursor · Esc home"
        self.c.itemconfig(self.title, text=title, fill=TARGET if self.exp else TEXT)
        self.c.itemconfig(self.info, text=info)

    def _paint(self, name: str, progress: float = 0.0, now: float = 0.0) -> None:
        x, y, bw, bh = self.rects[name]
        it = self.items[name]
        flashing = self.flash_until.get(name, 0) > now
        is_target = bool(self.exp and self.exp["state"] == "trial" and self.exp["trials"][self.exp["i"]][1] == name)
        outline = OK if flashing else TARGET if is_target else ACCENT if progress > 0 else LINE
        self.c.itemconfig(it["card"], fill="#1f3a2a" if flashing else CARD, outline=outline,
                          width=6 if is_target or flashing else 3)
        self.c.coords(it["fill"], x, y + bh * (1 - progress), x + bw, y + bh)
        self.c.tag_raise(it["label"])

    # gaze

    def on_samples(self, samples) -> None:
        rec, e = self.app.recorder, self.exp
        mode = "experiment" if e else "free"
        for s in samples:
            target = e["trials"][e["i"]][1] if e and e["state"] == "trial" else ""
            if rec:
                rec.sample(s, mode, target)
            if s.x is not None:
                self.gaze = (s.x, s.y)
            if e and e["state"] != "trial":
                continue
            for ev in self.detector.update(s.x, s.y, s.t):
                self._handle(ev, mode, target)
        if self.gaze and self.app.settings.show_cursor:
            x, y = self.gaze
            self.c.coords(self.cursor, x - 9, y - 9, x + 9, y + 9)
            self.c.tag_raise(self.cursor)
        else:
            self.c.coords(self.cursor, -20, -20, -20, -20)

    def _handle(self, ev, mode: str, target: str) -> None:
        e = self.exp
        if self.app.recorder:
            self.app.recorder.event(ev, self.detector.dwell_s, mode, e["i"] + 1 if e else "", target)
        if ev.type == GAZE_ENTER:
            if e:
                e["attempts"] += 1
            self._paint(ev.button, 0.0, ev.t)
        elif ev.type == DWELL_PROGRESS:
            self._paint(ev.button, ev.progress, ev.t)
        elif ev.type == GAZE_LEAVE:
            self._paint(ev.button, 0.0, ev.t)
        elif ev.type == BUTTON_SELECTED:
            self.flash_until[ev.button] = time.time() + 0.8
            self._paint(ev.button, 0.0, time.time())
            print(f"BUTTON_SELECTED {ev.button}")
            if e:
                self._trial_done(ev.button, timed_out=False)
            else:
                self.last = ev.button
                if self.app.settings.speak:
                    say(PHRASES[ev.button])
            self._refresh_header()

    def update(self, now: float) -> None:
        for name, until in list(self.flash_until.items()):
            if until <= now:
                del self.flash_until[name]
                self._paint(name, 0.0, now)
        e = self.exp
        if not e:
            return
        if e["state"] == "pause" and now >= e["until"]:
            e["state"], e["t0"], e["attempts"] = "trial", now, 0
            self.detector.reset()
            for name in BUTTONS:
                self._paint(name, 0.0, now)
            self._refresh_header()
        elif e["state"] == "trial" and now - e["t0"] > self.app.settings.trial_timeout_s:
            d = self.detector
            if d.current is not None:  # close the unfinished attempt so it is logged
                target = e["trials"][e["i"]][1]
                self._handle(DwellEvent(GAZE_LEAVE, d.current, now - d.start_t, now), "experiment", target)
                d.reset()
            self._trial_done("", timed_out=True)

    # experiment

    def start_experiment(self) -> None:
        reps = self.app.settings.trials_per_setting
        blocks = list(DWELL_SETTINGS)
        random.shuffle(blocks)
        trials, prev = [], None
        for d in blocks:
            for _ in range(reps):
                target = random.choice([b for b in BUTTONS if b != prev])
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
        self.overlay = [
            self.c.create_rectangle(w / 2 - 330, h / 2 - 130, w / 2 + 330, h / 2 + 130, fill=CARD, outline=OK, width=3),
            self.app.text(w / 2, h / 2 - 70, "Experiment complete", 26, weight="bold"),
            self.app.text(w / 2, h / 2 - 15, f"Accuracy {acc:.0f}%  ({len(ok)} of {len(e['results'])})", 20),
            self.app.text(w / 2, h / 2 + 25, f"Mean selection time {summary['mean_selection_time_s'] or 0:.1f} s", 20),
            self.app.text(w / 2, h / 2 + 85, "Enter = back to the board · Esc = home", 15, ACCENT),
        ]
        self.c.itemconfig(self.title, text="")
        self.c.itemconfig(self.info, text="")
        print(f"Experiment: {summary}")

    def on_key(self, e) -> None:
        key = e.keysym
        if key == "Escape":
            self.app.show(HomeScreen)
        elif self.exp and self.exp["state"] == "done" and key == "Return":
            self.exp = None
            self.detector.set_dwell(self.app.settings.dwell_s)
            self.layout()
        elif self.exp:
            return
        elif key in ("3", "4", "5"):
            self.app.settings.dwell_s = float(key)
            self.detector.set_dwell(float(key))
            self._refresh_header()
        elif key.lower() == "c":
            self.app.settings.show_cursor = not self.app.settings.show_cursor
        elif key.lower() == "e":
            self.layout()
            self.start_experiment()
