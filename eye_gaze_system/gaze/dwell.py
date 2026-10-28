"""Team 4 (26BIT0206): dwell-based selection.

* gaze enters a button             -> GAZE_ENTER, timer starts
* gaze stays on it                 -> DWELL_PROGRESS (progress 0..1)
* gaze leaves for > grace period   -> GAZE_LEAVE, timer resets
  (shorter gaps, such as blinks or tracker jitter, are tolerated)
* dwell time reached               -> BUTTON_SELECTED, then a cooldown on that button
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GAZE_ENTER = "GAZE_ENTER"
DWELL_PROGRESS = "DWELL_PROGRESS"
GAZE_LEAVE = "GAZE_LEAVE"
BUTTON_SELECTED = "BUTTON_SELECTED"

Rect = tuple[float, float, float, float]  # x, y, width, height


@dataclass
class DwellEvent:
    type: str
    button: str
    fixation_time: float
    t: float
    progress: float = 0.0


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


class DwellDetector:
    def __init__(self, buttons: dict[str, Rect], dwell_s: float = 3.0,
                 grace_s: float = 0.25, cooldown_s: float = 1.0, stick_px: float = 0.0):
        """stick_px: the button being looked at keeps the gaze until it is this far outside it,
        so jitter near an edge doesn't restart the timer."""
        self.buttons = dict(buttons)
        self.grace_s, self.cooldown_s, self.stick_px = grace_s, cooldown_s, stick_px
        self.set_dwell(dwell_s)
        self._selected_at: dict[str, float] = {}
        self._last_t: float | None = None

    def set_dwell(self, seconds: float) -> None:
        if not (_finite(seconds) and seconds > 0):
            raise ValueError("dwell time must be a positive number of seconds")
        self.dwell_s = float(seconds)
        self.reset()

    def reset(self) -> None:
        self.current: str | None = None
        self.start_t: float | None = None
        self._away_since: float | None = None

    def button_at(self, x, y) -> str | None:
        if not (_finite(x) and _finite(y)):
            return None
        for name, (bx, by, bw, bh) in self.buttons.items():
            if bx <= x <= bx + bw and by <= y <= by + bh:
                return name
        return None

    def _enter(self, button: str | None, t: float, events: list[DwellEvent]) -> None:
        if button is None or t - self._selected_at.get(button, -math.inf) < self.cooldown_s:
            return
        self.current, self.start_t, self._away_since = button, t, None
        events.append(DwellEvent(GAZE_ENTER, button, 0.0, t))

    def update(self, x, y, t: float) -> list[DwellEvent]:
        """Feed one gaze sample (x/y None during blinks or lost tracking). Returns the events it caused."""
        if self._last_t is not None and t < self._last_t:
            t = self._last_t  # never let time run backwards
        self._last_t = t
        events: list[DwellEvent] = []
        target = self.button_at(x, y)
        if self.current is not None and target != self.current and _finite(x) and _finite(y):
            bx, by, bw, bh = self.buttons[self.current]
            m = self.stick_px
            if bx - m <= x <= bx + bw + m and by - m <= y <= by + bh + m:
                target = self.current

        if self.current is not None and target != self.current:
            if self._away_since is None:
                self._away_since = t
            if t - self._away_since <= self.grace_s:
                return events  # brief gap: keep the timer
            fixation = self._away_since - self.start_t
            events.append(DwellEvent(GAZE_LEAVE, self.current, fixation, t))
            self.reset()
        elif self.current is not None:
            self._away_since = None

        if self.current is None:
            self._enter(target, t, events)
        if self.current is not None:
            fixation = t - self.start_t
            if fixation >= self.dwell_s:
                events.append(DwellEvent(BUTTON_SELECTED, self.current, fixation, t, 1.0))
                self._selected_at[self.current] = t
                self.reset()
            elif not events or events[-1].type != GAZE_ENTER:
                events.append(DwellEvent(DWELL_PROGRESS, self.current, fixation, t, fixation / self.dwell_s))
        return events
