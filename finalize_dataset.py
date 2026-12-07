"""JanusForge: reproduce Steps 19-23, without training any model.

Run from the repository root:
    python finalize_dataset.py

Requires the raw data under data/2024/races/, preprocess_all_races.py,
NumPy and pandas. Creates labeled CSV, quality-audited telemetry features,
feature_columns.json, and train/val/test CSVs under data/processed/.
"""
from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROCESSED = DATA_DIR / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "gap_seconds", "position", "follower_speed_mean", "ahead_speed_mean",
    "relative_speed_mean", "follower_speed_last", "ahead_speed_last",
    "relative_speed_last", "follower_throttle_mean", "ahead_throttle_mean",
    "follower_brake_frac", "ahead_brake_frac", "follower_rpm_mean",
    "ahead_rpm_mean", "follower_drs_active_frac", "ahead_drs_active_frac",
]
# Race splits are generated dynamically from all session keys in the dataset.
# The final two races (by sorted session key) are held out for validation/testing.


def read_utc(path: Path, date_column: str = "date") -> pd.DataFrame:
    data = pd.read_csv(path)
    data[date_column] = pd.to_datetime(
        data[date_column], format="mixed", utc=True, errors="coerce"
    )
    return data.dropna(subset=[date_column])


def remove_neutralizations(dataset: pd.DataFrame) -> pd.DataFrame:
    """Conservatively remove any [t-30, t+60] overlap with SC/VSC/red flags."""
    dataset = dataset.copy()
    dataset["time"] = pd.to_datetime(dataset["time"], format="mixed", utc=True)
    output, report = [], []

    for session_key, group in dataset.groupby("session_key", sort=False):
        control = read_utc(
            DATA_DIR / "2024" / "races" / str(session_key) / "race_control.csv"
        ).sort_values("date")
        control["msg"] = control["message"].fillna("").str.upper()

        finish = control.loc[control["msg"].eq("SESSION FINISHED"), "date"].min()
        if pd.isna(finish):
            raise ValueError(f"Official finish missing for race {session_key}")

        track_clear = control.loc[control["msg"].eq("TRACK CLEAR"), "date"]
        red_times = control.loc[control["msg"].eq("RED FLAG"), "date"]
        restart_times = control.loc[control["msg"].eq("SESSION STARTED"), "date"]

        def next_after(series: pd.Series, at: pd.Timestamp, default: pd.Timestamp):
            later = series.loc[series > at]
            return later.min() if len(later) else default

        periods = []
        for event in control.itertuples(index=False):
            if event.msg in ("VIRTUAL SAFETY CAR DEPLOYED", "SAFETY CAR DEPLOYED"):
                end = min(
                    next_after(track_clear, event.date, finish),
                    next_after(red_times, event.date, finish),
                    finish,
                )
                periods.append((event.date, end))
            elif event.msg == "RED FLAG":
                restart = next_after(restart_times, event.date, finish)
                end = min(restart + pd.Timedelta(seconds=60), finish)
                periods.append((event.date, end))

        excluded = pd.Series(False, index=group.index)
        for start, end in periods:
            excluded |= (
                (group["time"] - pd.Timedelta(seconds=30) <= end)
                & (group["time"] + pd.Timedelta(seconds=60) >= start)
            )

        remaining = group.loc[~excluded].copy()
        output.append(remaining)
        report.append({
            "race": group["race"].iloc[0],
            "before": len(group),
            "removed": int(excluded.sum()),
            "after": len(remaining),
            "positives": int(remaining["label"].sum()),
        })