"""Turn the integrated system's logs into the final gaze dataset and evaluation report.

    python integrated_system/build_dataset.py

Inputs (written by main.py, in integrated_system/data/):
    dwell_log.csv           Team 4's log, one row per dwell attempt
    experiment_trials.csv   one row per experiment trial (target, selected, time)

Outputs (same folder):
    final_gaze_dataset.csv  Team 5's interaction schema plus button names, dwell setting and mode
    evaluation_summary.csv  attempts, success rate and selection time per user and dwell setting
    evaluation_report.txt   the same numbers as text for the report
    dwell_analysis.csv/.png Team 4's analyze_results.py on the same log

Success rule: in experiment mode a row is successful when the dwell completed
on the expected button; outside experiments, when the dwell completed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
TEAM4_DIR = HERE.parent / "26BIT0206_Button selection"

BUTTONS = ["WATER", "FOOD", "HELP", "CALL", "EMERGENCY", "MESSAGE", "ENTERTAIN", "SPEAK", "EXIT"]
BUTTON_ID = {name: i for i, name in enumerate(BUTTONS, start=1)}  # 3x3 grid, row by row, like Team 5's targets

DATASET_COLUMNS = [
    # Team 5's INTERACTION_COLUMNS
    "timestamp", "user_id", "gaze_x", "gaze_y", "target_under_gaze", "expected_target",
    "fixation_time", "blink", "selection", "selection_success",
    # extra context
    "target_button", "expected_button", "dwell_setting", "mode",
]


def build(dwell: pd.DataFrame, trials: pd.DataFrame | None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Map Team 4's attempt rows onto the final dataset schema. Returns (dataset, cleaning counts)."""
    df = dwell.copy()
    counts = {"raw_rows": len(df)}
    df["user_id"] = df["user_id"].astype(str).str.strip()
    for col in ("timestamp", "gaze_x", "gaze_y", "fixation_time", "dwell_setting",
                "blink", "successful_selection"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["target_button"] = df["target_button"].fillna("").astype(str).str.strip()

    ok = (df["user_id"].ne("") & df["timestamp"].notna() & df["fixation_time"].ge(0)
          & df["target_button"].isin(BUTTONS) & df["successful_selection"].isin([0, 1]))
    counts["invalid_removed"] = int((~ok).sum())
    df = df[ok]
    before = len(df)
    df = df.drop_duplicates()
    counts["duplicates_removed"] = before - len(df)

    df["expected_button"] = ""
    if trials is not None and not trials.empty:
        for t in trials.itertuples():
            inside = (df["user_id"].eq(str(t.user_id)) & df["timestamp"].between(t.start_time, t.end_time))
            df.loc[inside, "expected_button"] = t.target
    in_experiment = df["expected_button"].ne("")
    completed = df["successful_selection"].eq(1)

    out = pd.DataFrame({
        "timestamp": df["timestamp"].map(
            lambda s: datetime.fromtimestamp(s, timezone.utc).isoformat(timespec="milliseconds")),
        "user_id": df["user_id"],
        "gaze_x": df["gaze_x"].round(1),
        "gaze_y": df["gaze_y"].round(1),
        "target_under_gaze": df["target_button"].map(BUTTON_ID),
        "expected_target": df["expected_button"].map(BUTTON_ID).astype("Int64"),
        "fixation_time": df["fixation_time"].round(3),
        "blink": df["blink"].map({1: "yes", 0: "no"}).fillna("unknown"),
        "selection": df["target_button"].map(BUTTON_ID).where(completed).astype("Int64"),
        "selection_success": (completed & (~in_experiment | df["target_button"].eq(df["expected_button"])))
        .map({True: "yes", False: "no"}),
        "target_button": df["target_button"],
        "expected_button": df["expected_button"],
        "dwell_setting": df["dwell_setting"],
        "mode": in_experiment.map({True: "experiment", False: "free"}),
    })
    counts["final_rows"] = len(out)
    return out.sort_values("timestamp").reset_index(drop=True), counts


def summarise(data: pd.DataFrame, trials: pd.DataFrame | None) -> pd.DataFrame:
    """Per user and dwell setting: attempts, completed and successful selections, times."""
    completed = data["selection"].notna()
    g = data.assign(completed=completed, success=data["selection_success"].eq("yes"),
                    fix_done=data["fixation_time"].where(completed))
    s = g.groupby(["user_id", "dwell_setting"]).agg(
        attempts=("completed", "size"),
        completed_selections=("completed", "sum"),
        successful=("success", "sum"),
        mean_fixation_s=("fix_done", "mean"),
    )
    s["success_rate_percent"] = 100 * s["successful"] / s["attempts"]
    if trials is not None and not trials.empty:
        t = trials.groupby(["user_id", "dwell_setting"]).agg(
            trials=("correct", "size"), trials_correct=("correct", "sum"),
            mean_selection_time_s=("time_taken", "mean"))
        t["selection_accuracy_percent"] = 100 * t["trials_correct"] / t["trials"]
        s = s.join(t, how="outer")
    return s.round(2)


def report(data: pd.DataFrame, summary: pd.DataFrame, counts: dict[str, int],
           trials: pd.DataFrame | None) -> str:
    completed = int(data["selection"].notna().sum())
    successful = int(data["selection_success"].eq("yes").sum())
    lines = [
        "BATCH 1 INTEGRATED SYSTEM - GAZE DATASET EVALUATION",
        "=" * 52,
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "DATASET",
        f"  Raw attempt rows:          {counts['raw_rows']}",
        f"  Invalid rows removed:      {counts['invalid_removed']}",
        f"  Duplicate rows removed:    {counts['duplicates_removed']}",
        f"  Final rows:                {counts['final_rows']}",
        f"  Users:                     {data['user_id'].nunique()}",
        "",
        "DWELL ATTEMPTS",
        f"  Attempts:                  {len(data)}",
        f"  Completed selections:      {completed}",
        f"  Successful selections:     {successful}",
        f"  Attempt success rate:      {100 * successful / len(data):.1f}%" if len(data) else "",
        f"  Mean fixation (completed): {data['fixation_time'][data['selection'].notna()].mean():.3f} s"
        if completed else "",
    ]
    if trials is not None and not trials.empty:
        lines += [
            "",
            "EXPERIMENT TRIALS",
            f"  Trials:                    {len(trials)}",
            f"  Selection accuracy:        {100 * trials['correct'].mean():.1f}%",
            f"  Mean selection time:       {trials['time_taken'].mean():.2f} s",
        ]
        by_dwell = trials.groupby("dwell_setting").agg(
            trials=("correct", "size"), accuracy_percent=("correct", "mean"),
            mean_selection_time_s=("time_taken", "mean"))
        by_dwell["accuracy_percent"] *= 100
        lines += ["", "BY DWELL SETTING", by_dwell.round(2).to_string()]
    lines += ["", "BY USER AND DWELL SETTING", summary.to_string(), "",
              "Selection accuracy uses experiment trials (expected vs selected button).",
              "Attempt success rate counts every logged dwell attempt, including abandoned ones.",
              "Neither number is a direct measure of webcam gaze accuracy; see the",
              "calibration leave-one-out error in data/calibration_data.csv for that."]
    return "\n".join(line for line in lines if line is not None) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA_DIR), help="folder with dwell_log.csv")
    args = ap.parse_args()
    data_dir = Path(args.data)

    log_path = data_dir / "dwell_log.csv"
    if not log_path.exists() or log_path.stat().st_size == 0:
        print(f"{log_path} not found. Run integrated_system/main.py first.")
        return
    trials_path = data_dir / "experiment_trials.csv"
    trials = pd.read_csv(trials_path) if trials_path.exists() else None

    data, counts = build(pd.read_csv(log_path), trials)
    summary = summarise(data, trials)
    text = report(data, summary, counts, trials)

    data.to_csv(data_dir / "final_gaze_dataset.csv", index=False)
    summary.to_csv(data_dir / "evaluation_summary.csv")
    (data_dir / "evaluation_report.txt").write_text(text)
    print(text)

    # Team 4's own analysis (success rate and selection time per dwell setting, with a chart).
    subprocess.run([sys.executable, str(TEAM4_DIR / "analyze_results.py"),
                    "--input", str(log_path),
                    "--out-csv", str(data_dir / "dwell_analysis.csv"),
                    "--out-png", str(data_dir / "dwell_analysis.png")], check=False)
    print(f"Saved final_gaze_dataset.csv, evaluation_summary.csv, evaluation_report.txt "
          f"and dwell_analysis.* in {data_dir}")


if __name__ == "__main__":
    main()
