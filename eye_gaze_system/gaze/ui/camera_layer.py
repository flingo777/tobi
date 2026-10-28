"""The picture behind every screen: the live camera (mirrored, with eye outlines) or a plain background.

Tkinter has no transparency, so translucent panels and button fills are
blended into this image ("tints") instead of being drawn as canvas items.
Text, outlines and the cursor are canvas items drawn on top.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageTk

from ..eyes import EYE_CONTOURS, IRIS_RINGS

Tint = tuple[float, float, float, float, str, float]  # x0, y0, x1, y1, "#rrggbb", alpha


def bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def draw_eyes(img: np.ndarray, pts: np.ndarray, closed: bool = False) -> None:
    """Eye outlines (red while the eyes are closed) and iris circles, as in the Team 2 detection demo."""
    scale = max(1, img.shape[1] // 640)
    colour = (80, 80, 255) if closed else (120, 230, 120)
    for contour in EYE_CONTOURS:
        cv2.polylines(img, [pts[list(contour)].astype(np.int32)], True, colour, 2 * scale if closed else scale,
                      cv2.LINE_AA)
    if closed:
        return
    for ring in IRIS_RINGS:
        r = pts[list(ring)]
        c = r.mean(axis=0)
        radius = float(np.linalg.norm(r - c, axis=1).mean())
        cv2.circle(img, (int(c[0]), int(c[1])), max(2, int(radius)), (255, 220, 80), scale, cv2.LINE_AA)
        cv2.circle(img, (int(c[0]), int(c[1])), 2 * scale, (255, 220, 80), -1, cv2.LINE_AA)


class CameraLayer:
    def __init__(self, canvas, source, background: str):
        self.canvas, self.source = canvas, source
        self.background = bgr(background)
        self.item = canvas.create_image(0, 0, anchor="nw", tags="camera")
        self.photo: ImageTk.PhotoImage | None = None
        self._key = None
        self.show_camera = True
        self.dim = 0.5
        self.eyes = True

    def reset(self) -> None:
        """Call after canvas.delete('all')."""
        self.item = self.canvas.create_image(0, 0, anchor="nw", tags="camera")
        self.photo, self._key = None, None

    def render(self, tints: list[Tint] = ()) -> None:
        """Redraw if a new camera frame arrived or the tints changed (cheap to call every tick)."""
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 2 or h < 2:
            return
        frame = self.source.frame if self.show_camera else None
        key = (frame[2] if frame else None, w, h, self.dim, self.eyes, tuple(tints))
        if key == self._key:
            return
        self._key = key
        img = self._camera(frame, w, h) if frame else np.full((h, w, 3), self.background, np.uint8)
        for x0, y0, x1, y1, colour, alpha in tints:
            x0, y0 = max(int(x0), 0), max(int(y0), 0)
            x1, y1 = min(int(x1), w), min(int(y1), h)
            if x1 > x0 and y1 > y0:
                region = img[y0:y1, x0:x1]
                region[:] = cv2.addWeighted(region, 1 - alpha, np.full_like(region, bgr(colour)), alpha, 0)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if self.photo is None or self.photo.width() != w or self.photo.height() != h:
            self.photo = ImageTk.PhotoImage(pil)
            self.canvas.itemconfig(self.item, image=self.photo)
        else:
            self.photo.paste(pil)
        self.canvas.tag_lower(self.item)

    def _camera(self, frame, w: int, h: int) -> np.ndarray:
        image, pts, _, closed = frame
        if self.eyes and pts is not None:
            image = image.copy()
            draw_eyes(image, pts, closed)
        ih, iw = image.shape[:2]
        scale = max(w / iw, h / ih)  # fill the screen, crop the overflow
        sw, sh = max(w, round(iw * scale)), max(h, round(ih * scale))
        img = cv2.resize(cv2.flip(image, 1), (sw, sh), interpolation=cv2.INTER_LINEAR)
        x0, y0 = (sw - w) // 2, (sh - h) // 2
        return cv2.convertScaleAbs(img[y0:y0 + h, x0:x0 + w], alpha=self.dim)
