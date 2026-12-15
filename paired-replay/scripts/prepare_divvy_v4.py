"""Reconstruct Chicago trip features locally from official monthly downloads."""
import argparse, hashlib, json, shutil, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MONTHS = (1, 4, 7, 10)
BASE = 'https://divvy-tripdata.s3.amazonaws.com/'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(folder):
    folder.mkdir(exist_ok=True, parents=True)
    blocks, inputs = [], []
    for month in MONTHS:
        path = folder / f'2024{month:02d}-divvy-tripdata.zip'
        url = BASE + path.name
        if not path.exists():
            part = path.with_suffix('.part')
            with urllib.request.urlopen(url, timeout=180) as src, part.open('wb') as out:
                shutil.copyfileobj(src, out)
            part.replace(path)
        with zipfile.ZipFile(path) as z, z.open(path.stem+'.csv') as stream:
            a = pd.read_csv(stream, usecols=['ride_id','started_at','ended_at','start_lat','start_lng','end_lat','end_lng'], dtype={'ride_id':str}, float_precision='round_trip')
        n = len(a)
        for col in ('started_at','ended_at'):
            a[col] = pd.to_datetime(a[col],format='mixed', errors='coerce')
        duration = (a.ended_at-a.started_at).dt.total_seconds()
        keep = duration.between(60,7200) & a.ride_id.str.fullmatch('[0-9a-fA-F]{16}',na=False)
        for role in ('start','end'):
            keep &= a[role+'_lat'].between(41.5,42.2) & a[role+'_lng'].between(-88.1,-87.4)
        a = a.loc[keep].copy()
        a['source'] = np.array([int(x,16) for x in a.ride_id],dtype=np.uint64)
        blocks.append(a.drop(columns='ride_id'))
        inputs.append(dict(url=url,sha256=digest(path),rows=n,kept=len(a)))
    x = pd.concat(blocks,ignore_index=True).drop_duplicates('source',keep=False)
    ids = np.random.default_rng(20261215).choice(len(x),1020000,replace=False)
    out = {}
    for prefix,sel in [('',ids[:1000000]),('query_',ids[1000000:])]:
        a = x.iloc[sel].sort_values(['ended_at','source'])
        def coords(key):
            return np.column_stack(((a[key+'_lng']+87.65)*111.32*np.cos(np.deg2rad(41.88)),(a[key+'_lat']-41.88)*111.32))
        p, q = coords('start'), coords('end')
        duration = (a.ended_at-a.started_at).dt.total_seconds().to_numpy()/60
        distance = np.linalg.norm(q-p,axis=1)
        t = a.ended_at
        def fraction(t):
            return (t-t.dt.floor('D')).dt.total_seconds().to_numpy()/86400
        cycles = [fraction(a.started_at),fraction(t),t.dt.weekday.to_numpy()/7,(t.dt.dayofyear.to_numpy()-1)/366]
        phases = np.column_stack(cycles)*2*np.pi
        v = np.column_stack((p/10,q/10,(q-p)/10,np.log1p(duration)/4,np.log1p(distance)/3,np.sin(phases),np.cos(phases)))
        assert v.shape==(len(sel),16) and np.isfinite(v).all()
        out[prefix+'vectors'] = v.astype('float32')
        out[prefix+'time'] = t.to_numpy(dtype='datetime64[ms]').astype('int64')
        out[prefix+'source'] = a.source.to_numpy(np.uint64)
    assert np.unique(np.r_[out['source'],out['query_source']]).size==1020000
    meta = dict(source='City of Chicago, Divvy System Data', home='https://divvybikes.com/system-data',
                license='https://divvybikes.com/data-license-agreement', inputs=inputs, eligible=len(x), seed=20261215,
                dimensions=16, corpus=1000000, query_pool=20000, local_timestamp_unit='milliseconds',
                arrays={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in out.items()})
    manifest = ROOT/'data/divvy-v4-manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == meta, 'Upstream or feature digest changed'
    else:
        manifest.write_text(json.dumps(meta,indent=2)+'\n')
    np.savez(folder/'divvy-v4.npz',**out)
    print(json.dumps(meta,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,required=True)
    prepare(ap.parse_args().cache)
