from pathlib import Path
import argparse, hashlib, json, zipfile
import numpy as np
import pandas as pd
from finalize_ms2 import build, FEATURES
from preprocess_ms2 import discover_races

CHANNELS = ['speed','throttle','brake','rpm','drs']
ROLES = [('follower','driver_number'),('ahead','driver_ahead')]
METRICS = ['speed_mean','speed_last','throttle_mean','brake_frac','rpm_mean','drs_active_frac']
TELEMETRY = [f'{role}_{m}' for role,_ in ROLES for m in METRICS] + ['relative_speed_mean','relative_speed_last']
MS1 = ['gap_seconds','position','follower_speed_mean','ahead_speed_mean','relative_speed_mean',
       'follower_speed_last','ahead_speed_last','relative_speed_last','follower_throttle_mean','ahead_throttle_mean',
       'follower_brake_frac','ahead_brake_frac','follower_rpm_mean','ahead_rpm_mean','follower_drs_active_frac','ahead_drs_active_frac']
KEY = ['year','session_key','time','driver_number','driver_ahead']
NS=1_000_000_000
REQ={'date','driver_number','session_key','speed','throttle','brake','rpm','drs','n_gear'}


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def locate(root,data,year,sid,driver):
    rel=Path(str(year))/'races'/str(sid)/'car_data'/f'driver_{driver}.csv'
    for path in (root/rel,data/rel):
        if path.is_file(): return path
    raise FileNotFoundError(str(rel))


def read_car(path,sid,driver):
    d=pd.read_csv(path)
    if d.empty or not REQ.issubset(d.columns): raise ValueError(f'Empty or missing columns: {path}')
    if not (pd.to_numeric(d.session_key,errors='coerce').eq(sid).all() and pd.to_numeric(d.driver_number,errors='coerce').eq(driver).all()):
        raise ValueError(f'Wrong driver/session: {path}')
    d['date']=pd.to_datetime(d.date,format='mixed',utc=True,errors='coerce').astype('datetime64[ns, UTC]')
    if d.date.isna().any(): raise ValueError(f'Invalid timestamps: {path}')
    raw_rows=len(d)
    d=d.sort_values('date',kind='stable').drop_duplicates('date',keep='last')
    brake=pd.to_numeric(d.brake.astype(str).str.lower().replace({'true':'1','false':'0'}),errors='coerce')
    if brake.max()>1: brake=brake/100
    drs=pd.to_numeric(d.drs,errors='coerce')
    d['brake']=brake.where(brake.between(0,1))
    d['drs']=np.where(drs.notna(),drs.isin([10,12,14]).astype(float),np.nan)
    for c,low,high in [('speed',0,450),('throttle',0,100),('rpm',0,25000)]:
        v=pd.to_numeric(d[c],errors='coerce'); d[c]=v.where(v.between(low,high))
    return d.date.array.asi8,d[CHANNELS].to_numpy(dtype=np.float64),raw_rows


def aggregate(times,values,q):
    """MS1 window (t-30,t], quality checks, and last-observation-only 1 Hz sequence."""
    left=np.searchsorted(times,q-30*NS,side='right'); right=np.searchsorted(times,q,side='right')
    count=right-left; present=count>0; last=np.maximum(right-1,0); first=np.minimum(left,len(times)-1)
    age=(q-times[last])/NS; span=(times[last]-times[first])/NS
    quality=present & (count>=20) & (span>=20) & (age>=0) & (age<=3)
    means=[]
    for c in range(values.shape[1]):
        v=values[:,c]; finite=np.isfinite(v)
        sums=np.r_[0.,np.cumsum(np.where(finite,v,0.))]; n=np.r_[0,np.cumsum(finite)]
        denom=n[right]-n[left]
        means.append(np.divide(sums[right]-sums[left],denom,out=np.full(len(q),np.nan),where=denom>0))
    last_speed=np.where(present,values[last,0],np.nan)
    agg=np.column_stack([means[0],last_speed,*means[1:]])
    quality &= np.isfinite(agg).all(axis=1)
    # we use 30 target instants t-29,...,t; never interpolate from future observations.
    grid=q[:,None]+np.arange(-29,1,dtype=np.int64)[None,:]*NS
    at=np.searchsorted(times,grid,side='right')-1; safe=np.maximum(at,0)
    valid=(at>=0)&(times[safe]>q[:,None]-30*NS)&(grid-times[safe]<=2*NS)
    assert (times[safe[valid]]<=grid[valid]).all()
    seq=np.where(valid[:,:,None],values[safe],np.nan).astype(np.float32)
    # we do not use extra sequence-specific row selection: masks carry gaps to the GRU.
    return agg,seq,quality,count


def attach_race(rows,cache):
    d=rows.reset_index(drop=True).copy(); n=len(d)
    d['time']=pd.to_datetime(d.time,format='mixed',utc=True).astype('datetime64[ns, UTC]')
    seq=np.full((n,30,10),np.nan,dtype=np.float32); eligible=np.ones(n,dtype=bool)
    for i,(role,col) in enumerate(ROLES):
        cols=[f'{role}_{m}' for m in METRICS]
        for c in cols: d[c]=np.nan
        for driver,idx in d.groupby(col).groups.items():
            idx=np.asarray(idx); q=d.loc[idx,'time'].array.asi8
            if int(driver) not in cache: eligible[idx]=False; continue
            t,v,_=cache[int(driver)]; agg,s,good,_=aggregate(t,v,q)
            d.loc[idx,cols]=agg; seq[idx,:,i*5:(i+1)*5]=s; eligible[idx]&=good
    d['relative_speed_mean']=d.follower_speed_mean-d.ahead_speed_mean
    d['relative_speed_last']=d.follower_speed_last-d.ahead_speed_last
    eligible &= np.isfinite(d[MS1].to_numpy(float)).all(axis=1)
    return d.loc[eligible].reset_index(drop=True),seq[eligible],eligible


def prepare(data,telemetry,common,output,archive, reuse_common=False):
    data,telemetry,common,output,archive=map(Path,(data,telemetry,common,output,archive))
    output.mkdir(parents=True,exist_ok=True); (output/'bundle_manifest.json').unlink(missing_ok=True)
    manifest=discover_races(data)
    assert len(manifest)==70
    if not reuse_common: build(data,common)
    summary=json.loads((common/'summary.json').read_text())
    for s,h in summary['sha256'].items():
        if digest(common/f'{s}.csv')!=h: raise ValueError(f'Common dataset checksum failed: {s}')
    raw=[pd.read_csv(common/f'{s}.csv') for s in ('train','val','test')]
    all_rows=pd.concat(raw,ignore_index=True); del raw
    assert set(all_rows.session_key)==set(manifest.session_key)
    for sid,rs in all_rows.groupby('session_key'):
        assert rs.split.nunique()==1 and rs.split.iloc[0]==manifest.set_index('session_key').loc[sid,'split']
    audits=[]; jobs=[]
    # inventory all drivers, not just drivers appearing in eligible windows.
    for r in manifest.itertuples(index=False):
        drivers=pd.read_csv(data/str(r.year)/'races'/str(r.session_key)/'drivers.csv')
        nums=sorted(drivers.driver_number.dropna().astype(int).unique())
        for driver in nums:
            try: path=locate(telemetry,data,r.year,r.session_key,driver); jobs.append((r.year,r.session_key,driver,path))
            except FileNotFoundError as e: audits.append({'year':r.year,'session_key':r.session_key,'driver':driver,'status':'missing','error':str(e)})
    if audits:
        pd.DataFrame(audits).to_csv(output/'telemetry_audit.csv',index=False)
        raise RuntimeError(f'{len(audits)} driver files missing; inspect telemetry_audit.csv, finish download and rerun.')
    total_jobs=len(jobs); paths={(y,s,d):p for y,s,d,p in jobs}
    stats=[]; invalid=[]; frames={s:[] for s in ('train','val','test')}; arrays={s:[] for s in frames}
    for r in manifest.itertuples(index=False):
        sid=int(r.session_key); year=int(r.year); cache={}
        for (y,s,d),p in paths.items():
            if (y,s)!=(year,sid): continue
            try:
                t,v,n=read_car(p,sid,d); cache[d]=(t,v,n)
                audits.append({'year':year,'session_key':sid,'driver':d,'status':'ok','rows':n,'unique_timestamps':len(t),'sha256':digest(p)})
            except Exception as e:
                invalid.append((year,sid,d)); audits.append({'year':year,'session_key':sid,'driver':d,'status':'invalid','error':str(e)})
        if invalid:
            pd.DataFrame(audits).to_csv(output/'telemetry_audit.csv',index=False)
            raise RuntimeError(f'Invalid telemetry: {invalid}; inspect telemetry_audit.csv')
        rows=all_rows.loc[all_rows.session_key.eq(sid)].copy()
        d,seq,good=attach_race(rows,cache)
        if d.empty: raise ValueError(f'Race {year}/{sid} has no eligible telemetry windows')
        assert len(d)==len(seq) and np.isfinite(d[MS1]).all().all()
        frames[r.split].append(d); arrays[r.split].append(seq)
        stats.append({'year':year,'session_key':sid,'race':r.race,'split':r.split,'before':len(rows),'before_positive':int(rows.label.sum()),'windows':len(d),'positives':int(d.label.sum()),'removed':int((~good).sum()),'removed_positives':int(rows.label.sum()-d.label.sum()),'sequence_missing_fraction':float(np.isnan(seq).mean())})
        print(f'{year}/{sid} {r.race}: {len(d):,}/{len(rows):,} windows',flush=True)
    assert len(audits)==total_jobs and all(a['status']=='ok' for a in audits)
    pd.DataFrame(audits).to_csv(output/'telemetry_audit.csv',index=False)
    stats=pd.DataFrame(stats); stats.to_csv(output/'race_counts.csv',index=False)
    manifest.to_csv(output/'race_manifest.csv',index=False)
    split_stats=[]
    for s in frames:
        d=pd.concat(frames[s],ignore_index=True); frames[s].clear()
        seq=np.concatenate(arrays[s],axis=0); arrays[s].clear()
        assert len(d)==len(seq) and not d.duplicated(KEY).any() and set(d.label)=={0,1}
        assert d.session_key.nunique()=={'train':42,'val':3,'test':25}[s]
        d['sequence_index']=np.arange(len(d))
        d.to_csv(output/f'{s}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        np.save(output/f'{s}_sequences.npy',seq,allow_pickle=False)
        split_stats.append({'split':s,'races':d.session_key.nunique(),'windows':len(d),'positives':int(d.label.sum()),'negatives':int(d.label.eq(0).sum())})
        del d,seq
    pd.DataFrame(split_stats).to_csv(output/'split_counts.csv',index=False)
    groups={'ms1':MS1,'common':FEATURES,'full':FEATURES+TELEMETRY}
    assert len(groups['full'])==45 and len(set(groups['full']))==45
    (output/'feature_columns.json').write_text(json.dumps(groups,indent=2))
    (output/'sequence_metadata.json').write_text(json.dumps({'channels':[f'{role}_{c}' for role,_ in ROLES for c in CHANNELS],'seconds':list(range(-29,1)),'shape':'N x 30 x 10','missing':'NaN; train-only scaling + explicit masks','max_age_seconds':2},indent=2))
    files=['telemetry_audit.csv','race_counts.csv','race_manifest.csv','split_counts.csv','feature_columns.json','sequence_metadata.json']+[f'{s}{suffix}' for s in frames for suffix in ['.csv.gz','_sequences.npy']]
    bundle={'version':1,'races':70,'driver_files':total_jobs,'windows':int(stats.windows.sum()),'positives':int(stats.positives.sum()),'original_common_windows':int(stats.before.sum()),'original_common_positives':int(stats.before_positive.sum()),'split_counts':split_stats,'common_summary':summary,'files':{f:digest(output/f) for f in files},'source_scripts':{p:digest(Path(__file__).parent/p) for p in ['prepare_telemetry_ms2.py','preprocess_ms2.py','finalize_ms2.py']}}
    (output/'bundle_manifest.json').write_text(json.dumps(bundle,indent=2))
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for f in files+['bundle_manifest.json']: z.write(output/f,f)
    print(json.dumps({k:v for k,v in bundle.items() if k not in ('files','common_summary','source_scripts')},indent=2)); print('Archive:',archive,'SHA256:',digest(archive))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data')); p.add_argument('--telemetry',type=Path,required=True); p.add_argument('--common',type=Path,default=Path('data/processed_ms2')); p.add_argument('--output',type=Path,default=Path('data/processed_telemetry')); p.add_argument('--archive',type=Path,default=Path('janusforge_telemetry_dataset.zip')); p.add_argument('--reuse-common',action='store_true'); a=p.parse_args(); prepare(a.data,a.telemetry,a.common,a.output,a.archive,a.reuse_common)
