"""Team 3 (26BME0222): calibration, gaze-to-screen mapping and user profiles.

Calibration shows 5 or 9 dots. For each dot every valid frame is kept (after
dropping outliers), so the model sees ~30 samples per dot instead of one
average. The mapping is a ridge regression from the eye features (iris
position, head pose, face position) to screen pixels. Two designs are tried,
linear and quadratic-in-iris, with a few regularisation strengths. The one
with the lowest leave-one-point-out error is kept, which is an honest
estimate of how it does on a dot it has not seen.

Accuracy is then measured on separate validation dots that were not used
for fitting at all.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import PROFILE_DIR

ALPHAS = (0.01, 0.1, 1.0, 10.0)
DESIGNS = ("linear", "quadratic")
# Smallest spread assumed per feature (iris x/y, yaw/pitch in degrees, face x/y, face scale).
# If the head hardly moved during calibration, a later movement then can't blow up the scaled value.
STD_FLOOR = np.array([0.01, 0.01, 2.0, 2.0, 0.02, 0.02, 0.005])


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
    """Four points between the calibration dots, never used for fitting."""
    return [(round(w * fx), round(h * fy)) for fx, fy in ((0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7))]


def drop_outliers(samples: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Remove samples whose iris position is far from the dot's median (saccades, mis-detections)."""
    if len(samples) < 5:
        return samples
    iris = samples[:, :2]
    med = np.median(iris, axis=0)
    mad = np.median(np.abs(iris - med), axis=0) + 1e-6
    keep = np.all(np.abs(iris - med) <= k * 1.4826 * mad, axis=1)
    return samples[keep] if keep.sum() >= 3 else samples


@dataclass
class GazeModel:
    design: str
    alpha: float
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray  # (n_terms, 2)

    @staticmethod
    def _terms(z: np.ndarray, design: str) -> np.ndarray:
        cols = [np.ones(len(z)), *z.T]
        if design == "quadratic":
            ix, iy = z[:, 0], z[:, 1]
            cols += [ix * ix, ix * iy, iy * iy]
        return np.column_stack(cols)

    @classmethod
    def fit(cls, X, Y, weights=None, design="quadratic", alpha=1.0) -> GazeModel:
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        floor = STD_FLOOR if X.shape[1] == len(STD_FLOOR) else 1e-6
        mean, std = X.mean(axis=0), np.maximum(X.std(axis=0), floor)
        A = cls._terms((X - mean) / std, design)
        w = np.ones(len(X)) if weights is None else np.asarray(weights, float)
        Aw, Yw = A * np.sqrt(w)[:, None], Y * np.sqrt(w)[:, None]
        penalty = alpha * np.eye(A.shape[1])
        penalty[0, 0] = 0.0  # don't shrink the intercept
        coef = np.linalg.solve(Aw.T @ Aw + penalty, Aw.T @ Yw)
        return cls(design, alpha, mean, std, coef)

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return self._terms((X - self.mean) / self.std, self.design) @ self.coef

    def to_dict(self) -> dict:
        return {"design": self.design, "alpha": self.alpha, "mean": self.mean.tolist(),
                "std": self.std.tolist(), "coef": self.coef.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> GazeModel:
        return cls(d["design"], float(d["alpha"]), np.array(d["mean"]), np.array(d["std"]), np.array(d["coef"]))


def _stack(points: list[tuple[tuple[int, int], np.ndarray]]):
    X = np.vstack([s for _, s in points])
    Y = np.vstack([np.tile(t, (len(s), 1)) for t, s in points])
    weights = np.concatenate([np.full(len(s), 1.0 / len(s)) for _, s in points])  # every dot counts equally
    return X, Y, weights


def point_errors(model: GazeModel, points) -> list[float]:
    """Distance (px) between each dot and the median prediction over its samples."""
    return [float(np.linalg.norm(np.median(model.predict(s), axis=0) - np.asarray(t))) for t, s in points]


def fit_calibration(points: list[tuple[tuple[int, int], np.ndarray]]) -> tuple[GazeModel, float]:
    """points: [(target_xy, samples (n, n_features))]. Returns (model, leave-one-point-out error px)."""
    points = [(t, drop_outliers(np.asarray(s, float))) for t, s in points if len(s)]
    if len(points) < 4:
        raise ValueError("need at least 4 calibration points with data")
    best = None
    for design in DESIGNS:
        for alpha in ALPHAS:
            errors = []
            for i in range(len(points)):
                model = GazeModel.fit(*_stack(points[:i] + points[i + 1:]), design=design, alpha=alpha)
                errors += point_errors(model, [points[i]])
            score = float(np.mean(errors))
            if best is None or score < best[0]:
                best = (score, design, alpha)
    score, design, alpha = best
    return GazeModel.fit(*_stack(points), design=design, alpha=alpha), score


def validate(model: GazeModel, points) -> dict:
    """Accuracy (mean dot error) and precision (sample spread) on held-out dots, in pixels."""
    errors = point_errors(model, points)
    spreads = [float(np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1))))
               for p in (model.predict(s) for _, s in points if len(s) > 1)]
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
            "user_id": self.user_id, "created": self.created, "screen": list(self.screen),
            "loo_error_px": round(self.loo_error_px, 1), "validation": self.validation,
            "model": self.model.to_dict()}, indent=2))
        return path

    @classmethod
    def load(cls, user_id: str, folder: Path = PROFILE_DIR) -> Profile | None:
        path = folder / f"{user_id}.json"
        try:
            d = json.loads(path.read_text())
            return cls(d["user_id"], tuple(d["screen"]), GazeModel.from_dict(d["model"]),
                       float(d["loo_error_px"]), d.get("validation", {}), d["created"])
        except (OSError, KeyError, ValueError, TypeError):
            return None


def list_users(folder: Path = PROFILE_DIR) -> list[str]:
    return sorted(p.stem for p in folder.glob("*.json")) if folder.exists() else []


def delete_profile(user_id: str, folder: Path = PROFILE_DIR) -> None:
    (folder / f"{user_id}.json").unlink(missing_ok=True)
