"""Build the three-season common-feature dataset; no network or telemetry required."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from preprocess_ms2 import discover_races, audit_raw, build_race_labels

def read_utc(path, date_column='date'):
    data = pd.read_csv(path)
    data[date_column] = pd.to_datetime(data[date_column], format='mixed', utc=True, errors='coerce')
    return data.dropna(subset=[date_column])

def remove_neutralizations(dataset: pd.DataFrame, data_dir) -> pd.DataFrame:
    """Conservatively remove any [t-30, t+60] overlap with SC/VSC/red flags."""
    dataset = dataset.copy()
    dataset["time"] = pd.to_datetime(dataset["time"], format="mixed", utc=True)
    output, report = [], []

    for session_key, group in dataset.groupby("session_key", sort=False):
        control = read_utc(
            data_dir / str(int(group["year"].iloc[0])) / "races" / str(session_key) / "race_control.csv"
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

    clean = pd.concat(output, ignore_index=True)
    return clean

# Feature allowlists: identifiers and future event information are never model inputs.
BASE = ['gap_seconds','position']
TREND = ['gap_change_10s','gap_change_20s','follower_lap','lap_difference',
         'follower_prev_lap_s','ahead_prev_lap_s','relative_prev_lap_s',
         'follower_prev_st_speed','ahead_prev_st_speed']
CONTEXT = ['follower_tyre_age','ahead_tyre_age','tyre_age_difference',
           'air_temperature','track_temperature','rainfall','humidity','wind_speed']
COMPOUNDS = ['SOFT','MEDIUM','HARD','INTERMEDIATE','WET','UNKNOWN']
CONTEXT += [f'{role}_compound_{c.lower()}' for role in ['follower','ahead'] for c in COMPOUNDS]
FEATURES = BASE + TREND + CONTEXT


def history_by_driver(table, date_column, columns):
    histories = {}
    for driver, group in table.groupby('driver_number'):
        h = group.sort_values(date_column)
        times = h[date_column].astype('datetime64[ns, UTC]').array.asi8
        values = h[columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        histories[int(driver)] = (times,values)
    return histories


def lookup(histories, driver, targets, ncols, max_age=None):
    """Backward historical lookup, with optional freshness limit."""
    out = np.full((len(targets),ncols),np.nan)
    if int(driver) not in histories: