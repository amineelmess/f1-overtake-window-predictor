# JanusForge Milestone 1 - reproducible race labeling pipeline
from pathlib import Path
import pandas as pd


# Keep known names where available; discover and include every other race folder.
KNOWN_RACE_NAMES = {
    9472: "Bahrain",
    9488: "Australia",
    9539: "Spain",
    9550: "Austria",
    9636: "São Paulo",
}

REQUIRED_RACE_FILES = (
    "position.csv", "laps.csv", "intervals.csv", "pit.csv",
    "overtakes.csv", "race_control.csv",
)


def discover_races(data_dir):
    """Find every 2024 race folder containing all required source tables."""
    races_dir = Path(data_dir) / "2024" / "races"
    if not races_dir.is_dir():
        raise FileNotFoundError(f"Race data directory not found: {races_dir}")

    folders = [p for p in races_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    folders.sort(key=lambda p: int(p.name))
    discovered = {}

    for folder in folders:
        missing = [name for name in REQUIRED_RACE_FILES if not (folder / name).is_file()]
        if missing:
            print(f"Skipping {folder.name}: missing {', '.join(missing)}")
            continue
        key = int(folder.name)
        discovered[key] = KNOWN_RACE_NAMES.get(key, f"Race {key}")

    if not discovered:
        raise RuntimeError(f"No complete race folders found under {races_dir}")

    print(f"Discovered {len(discovered)} complete race folders:")
    for key, name in discovered.items():
        print(f"  {key}: {name}")
    return discovered


def load_race_table(race_path, name, timestamp):
    df = pd.read_csv(race_path / f'{name}.csv')
    df[timestamp] = pd.to_datetime(df[timestamp], format='mixed', utc=True, errors='coerce')
    return df.dropna(subset=[timestamp])


def build_race_labels(session_key, name, data_dir):
    folder = data_dir / '2024' / 'races' / str(session_key)
    pos = load_race_table(folder, 'position', 'date').sort_values('date')
    laps = load_race_table(folder, 'laps', 'date_start')
    gaps = load_race_table(folder, 'intervals', 'date')
    pits = load_race_table(folder, 'pit', 'date')
    overtakes = load_race_table(folder, 'overtakes', 'date')
    flags = load_race_table(folder, 'race_control', 'date')

    laps['lap_duration'] = pd.to_numeric(laps['lap_duration'], errors='coerce')
    valid_laps = laps[laps['lap_duration'].between(30, 600)]
    start = valid_laps['date_start'].min()
    end = (valid_laps['date_start'] + pd.to_timedelta(valid_laps['lap_duration'], unit='s')).max()
    finish_times = flags.loc[flags['message'].eq('SESSION FINISHED'), 'date']
    finish = finish_times.min() if not finish_times.empty else end
    if pd.isna(finish):
        raise ValueError(f'No race finish for {name}')
    times = pd.date_range(start, end - pd.Timedelta(seconds=60), freq='10s')

    # Reconstruct the current race position at each 10-second snapshot.
    snapshots = []
    for d, history in pos.groupby('driver_number'):
        current = pd.merge_asof(
            pd.DataFrame({'time': times}),
            history[['date', 'position']].rename(columns={'date': 'last_position_update'}).sort_values('last_position_update'),
            left_on='time', right_on='last_position_update', direction='backward'
        )
        current['driver_number'] = d
        snapshots.append(current)
    snapshots = pd.concat(snapshots, ignore_index=True).dropna(subset=['position'])
    snapshots['position'] = snapshots['position'].astype(int)
    ambiguous_times = snapshots.loc[snapshots.duplicated(['time', 'position'], keep=False), 'time'].unique()
    snapshots = snapshots[~snapshots['time'].isin(ambiguous_times)].copy()
    ahead = snapshots[['time', 'position', 'driver_number']].rename(columns={'position': 'ahead_position', 'driver_number': 'driver_ahead'})
    snapshots['ahead_position'] = snapshots['position'] - 1
    pairs = snapshots.merge(ahead, on=['time', 'ahead_position'], how='left', validate='many_to_one')
    pairs = pairs[(pairs['position'] > 1) & pairs['driver_ahead'].notna()].copy()
    pairs['driver_ahead'] = pairs['driver_ahead'].astype(int)

    gaps['gap_seconds'] = pd.to_numeric(gaps['interval'], errors='coerce')
    joined = pd.merge_asof(
        pairs.sort_values('time'),
        gaps[['date', 'driver_number', 'gap_seconds']].rename(columns={'date':'gap_timestamp'}).sort_values('gap_timestamp'),