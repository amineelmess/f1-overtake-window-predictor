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
        return out
    times, values = histories[int(driver)]
    q = pd.DatetimeIndex(targets).astype('datetime64[ns, UTC]').asi8
    at = np.searchsorted(times,q,side='right')-1
    safe = np.maximum(at,0)
    valid = at>=0
    if max_age is not None:
        valid &= (q-times[safe]) <= max_age*1_000_000_000
    assert (times[safe[valid]]<=q[valid]).all()
    out[valid] = values[at[valid]]
    return out


def add_features(rows, folder):
    d = rows.reset_index(drop=True).copy()
    if d.empty: return d
    gaps = read_utc(folder/'intervals.csv')
    gaps['gap'] = pd.to_numeric(gaps['interval'],errors='coerce')
    gap_history=history_by_driver(gaps,'date',['gap'])
    pos_history=history_by_driver(read_utc(folder/'position.csv'),'date',['position'])
    # Historical gap changes require the same pair to be adjacent at the earlier time.
    for lag in (10,20):
        col = f'gap_change_{lag}s'
        d[col] = np.nan
        for (f,a), idx in d.groupby(['driver_number','driver_ahead']).groups.items():
            t = d.loc[idx,'time'] - pd.Timedelta(seconds=lag)
            old = lookup(gap_history,f,t,1,20)[:,0]
            fp = lookup(pos_history,f,t,1)[:,0]
            ap = lookup(pos_history,a,t,1)[:,0]
            ok = (fp == ap+1) & np.isfinite(old) & (old>0)
            d.loc[idx,col] = np.where(ok,d.loc[idx,'gap_seconds'].to_numpy()-old,np.nan)
    # Only use lap duration and speed-trap data after lap completion.
    laps = read_utc(folder/'laps.csv','date_start')
    laps['lap_duration'] = pd.to_numeric(laps['lap_duration'],errors='coerce')
    laps['st_speed'] = pd.to_numeric(laps['st_speed'],errors='coerce')
    laps = laps.loc[laps.lap_duration.between(30,600)].copy()
    laps['completed'] = laps.date_start + pd.to_timedelta(laps.lap_duration,unit='s')
    lap_history=history_by_driver(laps,'completed',['lap_duration','st_speed'])
    stints = pd.read_csv(folder/'stints.csv')
    for role, driver_col in [('follower','driver_number'),('ahead','driver_ahead')]:
        d[f'{role}_prev_lap_s']=np.nan; d[f'{role}_prev_st_speed']=np.nan
        d[f'{role}_tyre_age']=np.nan; compound=pd.Series('UNKNOWN',index=d.index)
        for driver, idx in d.groupby(driver_col).groups.items():
            p = lookup(lap_history,driver,d.loc[idx,'time'],2,300)
            d.loc[idx,f'{role}_prev_lap_s'] = p[:,0]
            d.loc[idx,f'{role}_prev_st_speed'] = p[:,1]
            # Assumes compound and starting age known at the beginning of each stint.
            # Do not use stint end or duration.
            st=stints.loc[stints.driver_number.eq(driver),['lap_start','tyre_age_at_start','compound']].dropna(subset=['lap_start']).sort_values('lap_start')
            if not st.empty:
                current=d.loc[idx,f'{role}_lap'].astype(int).to_numpy()
                start=st.lap_start.to_numpy(); at=np.searchsorted(start,current,side='right')-1
                ok=at>=0; safe=np.maximum(at,0)
                age=pd.to_numeric(st.tyre_age_at_start,errors='coerce').to_numpy(float)[safe]+current-start[safe]
                d.loc[idx,f'{role}_tyre_age']=np.where(ok,age,np.nan)
                values=st.compound.fillna('UNKNOWN').astype(str).str.upper().to_numpy()[safe]
                compound.loc[idx]=np.where(ok & np.isin(values,COMPOUNDS),values,'UNKNOWN')
        for c in COMPOUNDS: d[f'{role}_compound_{c.lower()}']=compound.eq(c).astype(int)
    d['relative_prev_lap_s']=d.follower_prev_lap_s-d.ahead_prev_lap_s
    d['lap_difference']=d.follower_lap-d.ahead_lap
    d['tyre_age_difference']=d.follower_tyre_age-d.ahead_tyre_age
    w=read_utc(folder/'weather.csv').sort_values('date')
    weather=['air_temperature','track_temperature','rainfall','humidity','wind_speed']
    d=pd.merge_asof(d.sort_values('time'),w[['date']+weather],left_on='time',right_on='date',direction='backward',tolerance=pd.Timedelta(minutes=5))
    assert (d.date.isna() | d.date.le(d.time)).all()
    d=d.drop(columns='date')
    for c in FEATURES: d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    return d


def build(data_dir, output):
    data_dir,output=Path(data_dir),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').unlink(missing_ok=True)
    manifest=discover_races(data_dir)
    raw=audit_raw(data_dir,manifest); raw.to_csv(output/'raw_audit.csv',index=False)
    manifest.to_csv(output/'race_manifest.csv',index=False)
    frames=[]; stats=[]
    for r in manifest.itertuples(index=False):
        labels,info,_=build_race_labels(int(r.session_key),r.race,data_dir,int(r.year))
        clean=remove_neutralizations(labels,data_dir)
        features=add_features(clean,data_dir/str(r.year)/'races'/str(r.session_key))
        if features.empty: raise ValueError(f'No eligible windows: {r.year}/{r.session_key}')
        features['split']=r.split
        frames.append(features)
        stats.append({**info,'split':r.split,'before_neutralization':len(labels),'windows':len(features),
                      'positives':int(features.label.sum()),'negatives':int(features.label.eq(0).sum())})
        print(f'{r.year} {r.session_key} {r.race}: {len(features):,} windows, {features.label.sum()} positive ({info["pit_source"]})',flush=True)
    all_data=pd.concat(frames,ignore_index=True).sort_values(['year','session_key','time','driver_number']).reset_index(drop=True)
    assert not all_data.duplicated(['session_key','time','driver_number']).any()
    assert all_data.gap_seconds.between(0,3,inclusive='right').all()
    assert set(all_data.label.unique())=={0,1}
    assert all_data[BASE].notna().all().all()
    assert all_data.groupby('session_key').split.nunique().eq(1).all()
    assert all_data.session_key.nunique()==70
    assert set(FEATURES).isdisjoint({'year','session_key','driver_number','driver_ahead','time','label','pit_source','split'})
    audit=pd.DataFrame(stats);audit.to_csv(output/'race_counts.csv',index=False)
    split_stats=all_data.groupby('split').agg(races=('session_key','nunique'),windows=('label','size'),positives=('label','sum')).reset_index()
    split_stats['negatives']=split_stats.windows-split_stats.positives
    assert split_stats.set_index('split').races.to_dict()=={'test':25,'train':42,'val':3}
    assert (split_stats.positives>0).all() and (split_stats.negatives>0).all()
    split_stats.to_csv(output/'split_counts.csv',index=False)
    for split in ['train','val','test']:
        all_data.loc[all_data.split.eq(split)].to_csv(output/f'{split}.csv',index=False)
    all_data[FEATURES].isna().mean().rename('missing_fraction').to_csv(output/'feature_missingness.csv')
    (output/'feature_columns.json').write_text(json.dumps({'base':BASE,'trend':BASE+TREND,'full':FEATURES},indent=2))
    summary={'races':70,'windows':len(all_data),'positives':int(all_data.label.sum()),'features':len(FEATURES),
             'proxy_pit_races':int(audit.pit_source.eq('pit_out_proxy').sum()),
             'sha256':{s:hashlib.sha256((output/f'{s}.csv').read_bytes()).hexdigest() for s in ['train','val','test']}}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(split_stats.to_string(index=False)); print(summary)
    return all_data

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path(__file__).parent/'data');p.add_argument('--output',type=Path,default=Path(__file__).parent/'data'/'processed_ms2');args=p.parse_args();build(args.data,args.output)
