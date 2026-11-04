"""Team 5 (26BIT0140): final gaze dataset, cleaning and evaluation.

    python run.py evaluate

Reads every session in data/sessions/ and writes to data/results/:

final_gaze_dataset.csv  all dwell attempts from all users, cleaned
trials.csv              all experiment trials
sessions.csv            per session: data quality, calibration accuracy
summary_by_dwell.csv    selection accuracy and time for 3 s / 4 s / 5 s
summary_by_user.csv     the same per user (and per source: webcam vs Tobii)
evaluation.png          four charts for the report
report.md               all of the above as text
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BUTTONS, RESULTS_DIR, SESSION_DIR
from .recorder import ATTEMPT_COLUMNS, TRIAL_COLUMNS

DATASET_COLUMNS = ["user_id", "timestamp", "gaze_x", "gaze_y", "target_button", "expected_button",
                   "fixation_time", "blink", "selected", "successful_selection", "dwell_s", "mode",
                   "trial", "source", "session_id"]

INK, INK_2, GRID, BAR = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"


def load_sessions(root: Path = SESSION_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (attempts, trials, sessions) for every session folder under root."""
    attempts, trials, sessions = [], [], []
    for d in sorted(p for p in root.glob("*") if (p / "session.json").exists()):
        info = json.loads((d / "session.json").read_text())
        row = {k: info.get(k) for k in ("session_id", "user_id", "source", "started", "duration_s")}
        row["calibration_error_px"] = info.get("calibration", {}).get("accuracy_px")
        row.update(_sample_quality(d / "samples.csv"))
        sessions.append(row)
        for name, out in (("attempts.csv", attempts), ("trials.csv", trials)):
            if (d / name).exists() and (d / name).stat().st_size:
                out.append(pd.read_csv(d / name, dtype={"user_id": str}))
    cat = lambda frames, cols: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    return cat(attempts, ATTEMPT_COLUMNS), cat(trials, TRIAL_COLUMNS), pd.DataFrame(sessions)


def _sample_quality(path: Path) -> dict:
    """Frames, effective rate, face-detection and valid-gaze percentages, blinks per minute."""
    if not path.exists():
        return {}
    s = pd.read_csv(path, usecols=["t", "face", "blink", "valid"])
    if len(s) < 2:
        return {"frames": len(s)}
    span = s["t"].iloc[-1] - s["t"].iloc[0]
    blinks = int((s["blink"].diff() == 1).sum())
    return {"frames": len(s), "rate_hz": round(len(s) / span, 1) if span > 0 else None,
            "face_detected_pct": round(100 * s["face"].mean(), 1),
            "valid_gaze_pct": round(100 * s["valid"].mean(), 1),
            "blinks_per_min": round(blinks / span * 60, 1) if span > 0 else None}


def clean_attempts(a: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop incomplete, impossible and duplicate rows; map to the final dataset columns."""
    counts = {"raw": len(a)}
    a = a.copy()
    for col in ("fixation_time", "gaze_x", "gaze_y", "dwell_s"):
        a[col] = pd.to_numeric(a[col], errors="coerce")
    user = a["user_id"].fillna("").astype(str).str.strip()
    ok = (user.ne("") & a["button"].isin(BUTTONS) & a["fixation_time"].ge(0)
          & a["dwell_s"].gt(0) & a["selected"].isin(["yes", "no"]))
    counts["invalid"] = int((~ok).sum())
    a = a[ok]
    counts["duplicates"] = int(a.duplicated().sum())
    a = a.drop_duplicates()
    counts["no_gaze_position"] = int(a["gaze_x"].isna().sum())  # kept: the attempt still happened
    out = pd.DataFrame({
        "user_id": a["user_id"], "timestamp": a["timestamp"], "gaze_x": a["gaze_x"], "gaze_y": a["gaze_y"],
        "target_button": a["button"], "expected_button": a["target"].fillna(""),
        "fixation_time": a["fixation_time"], "blink": a["blink"], "selected": a["selected"],
        "successful_selection": a["success"], "dwell_s": a["dwell_s"], "mode": a["mode"],
        "trial": a["trial"], "source": a["source"], "session_id": a["session_id"]})
    counts["final"] = len(out)
    return out.sort_values(["user_id", "timestamp"]).reset_index(drop=True), counts


def summarise(trials: pd.DataFrame, data: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Selection accuracy and time from experiment trials, plus attempt counts from the dataset."""
    t = trials.assign(ok=trials["correct"].eq("yes"), timeout=trials["timed_out"].eq("yes"),
                      time_ok=trials["selection_time"].where(trials["correct"].eq("yes")))
    s = t.groupby(by).agg(trials=("ok", "size"), correct=("ok", "sum"), timeouts=("timeout", "sum"),
                          mean_selection_time_s=("time_ok", "mean"),
                          median_selection_time_s=("time_ok", "median"),
                          attempts_per_trial=("attempts", "mean"))
    s["accuracy_pct"] = 100 * s["correct"] / s["trials"]
    dwell = data[data["mode"] != "blink"]  # blink-triggered emergencies are not dwell attempts
    a = dwell.assign(done=dwell["selected"].eq("yes")).groupby(by).agg(
        dwell_attempts=("done", "size"), completed=("done", "sum"))
    s = s.join(a, how="outer")
    dwell_attempts = s["dwell_attempts"].where(s["dwell_attempts"] > 0)  # avoid 0/0 for a group with no attempts
    s["completion_pct"] = 100 * s["completed"] / dwell_attempts
    return s.round(2)


def _bars(ax, labels, values, title, unit, ymax=None):
    values = [0 if pd.isna(v) else v for v in values]
    ax.bar(range(len(values)), values, color=BAR, width=0.6, zorder=3)
    ax.set_xticks(range(len(values)), labels, color=INK_2)
    pad = max(0.0, (3 - len(values)) / 2)  # one or two bars stay bar-width, centred
    ax.set_xlim(-0.6 - pad, len(values) - 0.4 + pad)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_ylabel(unit, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=INK_2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    top = ymax or (max(values) * 1.2 if values and max(values) > 0 else 1)
    ax.set_ylim(0, top)
    for i, v in enumerate(values):
        ax.text(i, v + top * 0.02, f"{v:.0f}" if unit == "%" else f"{v:.1f}", ha="center",
                va="bottom", color=INK, fontsize=9)


def plot(by_dwell: pd.DataFrame, by_user: pd.DataFrame, sessions: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
    dwell_labels = [f"{d:g} s" for d in by_dwell.index]
    _bars(axes[0, 0], dwell_labels, by_dwell["accuracy_pct"], "Selection accuracy by dwell time", "%", 105)
    _bars(axes[0, 1], dwell_labels, by_dwell["mean_selection_time_s"], "Mean selection time by dwell time", "s")
    totals = by_user.groupby(level="user_id")[["correct", "trials"]].sum()
    users = 100 * totals["correct"] / totals["trials"].clip(lower=1)
    _bars(axes[1, 0], list(users.index), list(users.values), "Selection accuracy by user", "%", 105)
    calib = sessions.dropna(subset=["calibration_error_px"]).groupby("user_id")["calibration_error_px"].min()
    if len(calib):
        _bars(axes[1, 1], list(calib.index), list(calib.values), "Calibration error by user (best session)", "px")
    else:
        axes[1, 1].axis("off")
        axes[1, 1].text(0.5, 0.5, "No webcam calibrations recorded", ha="center", color=INK_2)
    fig.tight_layout(pad=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    fmt = lambda v: "" if pd.isna(v) else (f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))
    return head + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def run(root: Path = SESSION_DIR, out: Path = RESULTS_DIR) -> str:
    attempts, trials, sessions = load_sessions(root)
    if sessions.empty:
        return f"No sessions found in {root}. Run the app first (python run.py)."
    out.mkdir(parents=True, exist_ok=True)
    data, counts = clean_attempts(attempts)
    for col in ("dwell_s", "selection_time", "attempts"):
        trials[col] = pd.to_numeric(trials[col], errors="coerce")
    trials = trials.merge(sessions[["session_id", "source"]], on="session_id", how="left")

    data.to_csv(out / "final_gaze_dataset.csv", index=False)
    trials.to_csv(out / "trials.csv", index=False)
    sessions.to_csv(out / "sessions.csv", index=False)
    lines = [f"# Gaze dataset evaluation\n\nGenerated {datetime.now():%Y-%m-%d %H:%M} from "
             f"{len(sessions)} sessions, {sessions['user_id'].nunique()} users.\n",
             "## Dataset\n",
             f"- Dwell attempts recorded: {counts['raw']}",
             f"- Removed as invalid: {counts['invalid']}, duplicates: {counts['duplicates']}",
             f"- Final rows: {counts['final']} (`final_gaze_dataset.csv`); "
             f"{counts['no_gaze_position']} have no average gaze position (tracking lost throughout)",
             f"- Completed dwell selections: {int((data['selected'].eq('yes') & data['mode'].ne('blink')).sum())}",
             f"- EMERGENCY triggered by blinking: {int(data['mode'].eq('blink').sum())}\n",
             "## Sessions and data quality\n",
             _table(sessions.set_index("session_id").drop(columns=["started"], errors="ignore")), ""]

    if trials.empty:
        lines.append("No experiment trials yet. Run `python run.py --experiment` for accuracy and timing.")
    else:
        by_dwell = summarise(trials, data, ["dwell_s"])
        by_user = summarise(trials, data, ["user_id", "source", "dwell_s"])
        by_dwell.to_csv(out / "summary_by_dwell.csv")
        by_user.to_csv(out / "summary_by_user.csv")
        plot(by_dwell, by_user, sessions, out / "evaluation.png")
        acc = 100 * trials["correct"].eq("yes").mean()
        ok_times = trials.loc[trials["correct"].eq("yes"), "selection_time"]
        lines += ["## Experiment results\n",
                  f"- Trials: {len(trials)}, correct: {int(trials['correct'].eq('yes').sum())} "
                  f"(**{acc:.1f}% selection accuracy**), timed out: {int(trials['timed_out'].eq('yes').sum())}",
                  f"- Mean selection time (correct trials): **{ok_times.mean():.2f} s**\n" if len(ok_times) else "",
                  "### By dwell time\n", _table(by_dwell), "",
                  "### By user and source\n", _table(by_user), "",
                  "![charts](evaluation.png)\n",
                  "Selection time runs from the moment the target is shown until it is selected, so it "
                  "includes finding the target and the dwell itself. Accuracy counts a trial as correct "
                  "when the selected button is the target; a timeout counts as incorrect."]
    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report)
    return report + f"\nResults written to {out}\n"
