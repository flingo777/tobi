"""Summarise a recorded session and produce graphs for the report.

    python scripts/analyze_session.py data/eye_features_U01_20261013_101500.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def summarise(df: pd.DataFrame) -> dict[str, float]:
    duration = df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]
    # A blink event = a run of consecutive blink=True frames.
    starts = df["blink"] & ~df["blink"].shift(fill_value=False)
    blinks = int(starts.sum())
    return {
        "frames": len(df),
        "duration_s": round(duration, 2),
        "fps": round(len(df) / duration, 1) if duration > 0 else 0.0,
        "face_detection_rate_%": round(100 * df["face_detected"].mean(), 1),
        "valid_rate_%": round(100 * df["valid"].mean(), 1),
        "blinks": blinks,
        "blinks_per_min": round(blinks / duration * 60, 1) if duration > 0 else 0.0,
        "mean_confidence": round(df["confidence"].mean(), 3),
    }


def plot(df: pd.DataFrame, out: Path) -> None:
    t = df["timestamp"] - df["timestamp"].iloc[0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    ear = (df["ear_left"] + df["ear_right"]) / 2
    ax1.plot(t, ear, lw=1, label="mean EAR")
    ax1.fill_between(t, 0, 0.45, where=df["blink"], color="tab:red", alpha=0.25, label="blink")
    ax1.set_ylim(0, 0.45)
    ax1.set_ylabel("EAR")
    ax1.legend(loc="upper right")
    ax1.set_title("Eye Aspect Ratio and detected blinks")

    ax2.plot(t, df["gaze_ratio_x"], lw=1, label="iris ratio x")
    ax2.plot(t, df["gaze_ratio_y"], lw=1, label="iris ratio y")
    ax2.set_ylabel("ratio (0-1)")
    ax2.set_xlabel("time (s)")
    ax2.legend(loc="upper right")
    ax2.set_title("Normalised iris position (input to calibration)")

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for col in ("face_detected", "valid", "blink"):
        df[col] = df[col].astype(str).str.lower() == "true"

    stats = summarise(df)
    for k, v in stats.items():
        print(f"{k:>24}: {v}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    png = out / (Path(args.csv).stem + ".png")
    plot(df, png)
    print(f"\nGraph -> {png}")


if __name__ == "__main__":
    main()
