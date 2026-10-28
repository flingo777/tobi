"""Team 3 (26BME0222): calibration, gaze-to-screen mapping and user profiles.

The user follows 9 (or 5) dots, then 4 check dots. Every valid frame is
kept, outlier frames are dropped, and each dot is summarised by the median
of its features. That makes it robust to the eyes drifting or blinking while
on a dot.

The mapping is one small linear model per axis:
  screen_x from the iris position along the eye (+ face position / head yaw)
  screen_y from eye openness, iris height and head pitch
Which features each axis uses, and how strongly the model is regularised,
is chosen by leave-one-dot-out error: fit on all dots but one, predict the
one left out. When candidates are about equally good, the simplest wins, since
on a webcam extra terms mostly fit noise. Accuracy is first measured on the
check dots (never seen by the model); the final model then uses all dots.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import FEATURES, PROFILE_DIR

PROFILE_VERSION = 2
X_SETS = (("iris_x",), ("iris_x", "face_x"), ("iris_x", "yaw"), ("iris_x", "face_x", "yaw"))
Y_SETS = (("open",), ("iris_y",), ("iris_y", "open"), ("open", "pitch"), ("iris_y", "pitch"),
          ("iris_y", "open", "pitch"), ("open", "pitch", "face_y"), ("iris_y", "open", "face_y"))
ALPHAS = (0.0, 0.3, 1.0, 3.0)
# Smallest spread assumed per feature, so a feature that hardly varied during calibration
# can't produce huge values later (iris/open in eye widths, angles in degrees, face in image fractions).
STD_FLOOR = {"iris_x": 0.01, "iris_y": 0.005, "open": 0.01, "yaw": 1.5, "pitch": 1.5,
             "face_x": 0.01, "face_y": 0.01, "face_scale": 0.003}
COL = {name: i for i, name in enumerate(FEATURES)}


def target_points(n: int, w: int, h: int, margin: float = 0.1) -> list[tuple[int, int]]:
    """5 points (corners + centre) or 9 points (3x3 grid), row by row."""
    xs = [round(w * margin), w // 2, round(w * (1 - margin))]
    ys = [round(h * margin), h // 2, round(h * (1 - margin))]
    grid = [(x, y) for y in ys for x in xs]
    if n == 9:
        return grid
    if n == 5:
        return [grid[0], grid[2], grid[4], grid[6], grid[8]]
    raise ValueError("calibration uses 5 or 9 points")


def validation_points(w: int, h: int) -> list[tuple[int, int]]:
    """Four points between the calibration dots."""
    return [(round(w * fx), round(h * fy)) for fx, fy in ((0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7))]


def drop_outliers(samples: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Remove frames whose iris position or eye openness is far from the dot's median (saccades, half-blinks)."""
    if len(samples) < 5:
        return samples
    cols = samples[:, :3]
    med = np.median(cols, axis=0)
    mad = np.median(np.abs(cols - med), axis=0) + 1e-6
    keep = np.all(np.abs(cols - med) <= k * 1.4826 * mad, axis=1)
    return samples[keep] if keep.sum() >= 3 else samples


@dataclass
class AxisModel:
    """screen coordinate = intercept + coef · standardised(features)."""

    names: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray  # intercept first

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, names, alpha: float) -> AxisModel:
        F = X[:, [COL[n] for n in names]]
        mean = F.mean(axis=0)
        std = np.maximum(F.std(axis=0), [STD_FLOOR[n] for n in names])
        A = np.column_stack([np.ones(len(F)), (F - mean) / std])
        penalty = (alpha + 1e-6) * np.eye(A.shape[1])  # tiny ridge keeps the solve defined for constant features
        penalty[0, 0] = 0.0
        coef = np.linalg.solve(A.T @ A + penalty, A.T @ y)
        return cls(tuple(names), mean, std, coef)

    def predict(self, X: np.ndarray) -> np.ndarray:
        F = np.atleast_2d(X)[:, [COL[n] for n in self.names]]
        return self.coef[0] + ((F - self.mean) / self.std) @ self.coef[1:]

    def to_dict(self) -> dict:
        return {"features": list(self.names), "mean": self.mean.tolist(), "std": self.std.tolist(),
                "coef": self.coef.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> AxisModel:
        return cls(tuple(d["features"]), np.array(d["mean"]), np.array(d["std"]), np.array(d["coef"]))


@dataclass
class GazeModel:
    x: AxisModel
    y: AxisModel

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return np.column_stack([self.x.predict(X), self.y.predict(X)])

    @property
    def design(self) -> str:
        return f"x~{'+'.join(self.x.names)}  y~{'+'.join(self.y.names)}"

    def to_dict(self) -> dict:
        return {"x": self.x.to_dict(), "y": self.y.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> GazeModel:
        return cls(AxisModel.from_dict(d["x"]), AxisModel.from_dict(d["y"]))


def _select(X: np.ndarray, y: np.ndarray, candidates) -> tuple[AxisModel, np.ndarray]:
    """Pick features + alpha for one axis by leave-one-dot-out; returns (model on all dots, LOO errors)."""
    results = []
    for names in candidates:
        for alpha in ALPHAS:
            errs = np.array([y[i] - AxisModel.fit(np.delete(X, i, 0), np.delete(y, i), names, alpha).predict(X[i])[0]
                             for i in range(len(X))])
            results.append((float(np.mean(np.abs(errs))), len(names), -alpha, names, alpha, errs))
    best = min(r[0] for r in results)
    # simplest (fewest features, then strongest regularisation) among those within 5 % / 5 px of the best
    ok = [r for r in results if r[0] <= best * 1.05 + 5]
    _, _, _, names, alpha, errs = min(ok, key=lambda r: (r[1], r[2], r[0]))
    return AxisModel.fit(X, y, names, alpha), errs


def fit_calibration(points: list[tuple[tuple[int, int], np.ndarray]]) -> tuple[GazeModel, float]:
    """points: [(target_xy, samples (n, len(FEATURES)))]. Returns (model, leave-one-dot-out error in px)."""
    points = [(t, drop_outliers(np.asarray(s, float))) for t, s in points if len(s)]
    if len(points) < 4:
        raise ValueError("need at least 4 calibration points with data")
    X = np.array([np.median(s, axis=0) for _, s in points])
    T = np.array([t for t, _ in points], float)
    mx, ex = _select(X, T[:, 0], X_SETS)
    my, ey = _select(X, T[:, 1], Y_SETS)
    return GazeModel(mx, my), float(np.mean(np.hypot(ex, ey)))


def validate(model: GazeModel, points) -> dict:
    """Accuracy (dot error) and precision (sample spread) on dots the model has not seen, in pixels."""
    errors, spreads = [], []
    for t, s in points:
        pred = model.predict(drop_outliers(np.asarray(s, float)))
        errors.append(float(np.linalg.norm(np.median(pred, axis=0) - np.asarray(t))))
        if len(pred) > 1:
            spreads.append(float(np.sqrt(np.mean(np.sum((pred - pred.mean(axis=0)) ** 2, axis=1)))))
    return {"accuracy_px": float(np.mean(errors)), "precision_px": float(np.mean(spreads)) if spreads else 0.0,
            "point_errors_px": [round(e, 1) for e in errors]}


@dataclass
class Profile:
    user_id: str
    screen: tuple[int, int]
    model: GazeModel
    loo_error_px: float
    validation: dict = field(default_factory=dict)
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def accuracy_px(self) -> float:
        return self.validation.get("accuracy_px", self.loo_error_px)

    def save(self, folder: Path = PROFILE_DIR) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.user_id}.json"
        path.write_text(json.dumps({
            "version": PROFILE_VERSION, "user_id": self.user_id, "created": self.created,
            "screen": list(self.screen), "loo_error_px": round(self.loo_error_px, 1),
            "validation": self.validation, "model": self.model.to_dict()}, indent=2))
        return path

    @classmethod
    def load(cls, user_id: str, folder: Path = PROFILE_DIR) -> Profile | None:
        """The saved profile, or None if missing, unreadable or from an older version."""
        try:
            d = json.loads((folder / f"{user_id}.json").read_text())
            if d.get("version") != PROFILE_VERSION:
                return None
            return cls(d["user_id"], tuple(d["screen"]), GazeModel.from_dict(d["model"]),
                       float(d["loo_error_px"]), d.get("validation", {}), d["created"])
        except (OSError, KeyError, ValueError, TypeError):
            return None


def list_users(folder: Path = PROFILE_DIR) -> list[str]:
    return sorted(p.stem for p in folder.glob("*.json")) if folder.exists() else []


def delete_profile(user_id: str, folder: Path = PROFILE_DIR) -> None:
    (folder / f"{user_id}.json").unlink(missing_ok=True)
