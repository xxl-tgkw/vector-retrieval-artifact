"""Additional timings on fixed panels. See PROTOCOL.md before executing."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import faiss
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / ".deps")]
from rtree import index as ri
from run_operational import Index, dump, load, sha, now, elapsed
from run_fresh_v4 import data, GRID, measure

FRESH = ROOT / 'results/fresh_v4'
POLICIES = ['ivf_fixed', 'ivf_rebuilt']
N = 1_000_000


def spatial_input():
    with np.load(ROOT/'data/tlc2025.npz') as f:
        d = {k: f[k] for k in f.files}
    with np.load(ROOT/'data/zone-catalog.npz') as f:
        d['catalog'] = f['xy_km'].astype(float)
    for key in ('','query_'):
        assert np.array_equal(d['catalog'][d[key+'pickup_zone']], d[key+'pickup_xy_km'])
    assert len(np.unique(np.r_[d['source_ids'],d['query_source_ids']])) == N + 20000
    return d


def spatial_truth(d, seed):
    w = load(HERE.parent/'scale_readers/logs'/f'tlc_1000000_{seed}_workload.json.gz')
    for key, raw in zip(['vectors','query_vectors','time','query_time','source','query_source'],
                        ['vectors','queries','completion_s','query_completion_s','source_ids','query_source_ids']):
        assert w['arrays'][key] == sha(d[raw])
    assert len({q for e in w['rounds'] for q in e['qi']}) == 6400
    xy = d['pickup_xy_km'].astype(float)
    x = d['vectors'].astype(float)
    events = []
    for t, panel in enumerate(w['rounds'], 1):
        n = panel['active']
        qi = np.array(panel['qi'])
        assert n == 500000 + 100000*t and len(qi)==1280
        assert d['query_completion_s'][qi].max() <= d['completion_s'][n-1]
        truth = np.empty((len(qi), 10), dtype=np.int64)
        qz = d['query_pickup_zone'][qi]
        masks = {}
        ties = 0
        for z in np.unique(qz):
            js = np.flatnonzero(qz == z)
            point = d['query_pickup_xy_km'][qi[js[0]]].astype(float)
            active = np.zeros(N, dtype=bool)
            active[:n] = cdist(point[None],xy[:n],'sqeuclidean')[0] <= 9.
            ids = np.flatnonzero(active)
            assert len(ids) >= 10
            masks[str(z)] = sha(np.packbits(active, bitorder='little'))
            eligible = x[ids]
            for j in js:
                ds = cdist(d['queries'][qi[j]][None],eligible,'sqeuclidean')[0]
                idx = np.argpartition(ds,9)[:10]
                truth[j] = ids[idx[np.argsort(ds[idx],kind='stable')]]
                kth = ds[idx].max()
                ties += int(np.sum(ds==kth) > np.sum(ds[idx]==kth))
        events.append(dict(active=n, qi=qi.tolist(), truth=truth.tolist(), masks=masks, ties=ties))
        print('NYC oracle', seed,t,flush=True)
    return events


class Zones:
    def __init__(self,d):
        self.xy=d['catalog']
        self.z=d['pickup_zone']
        self.qz=d['query_pickup_zone']
        valid = np.flatnonzero(np.isfinite(self.xy).all(1))
        self.tree=ri.Index((int(i),(*self.xy[i],*self.xy[i]),None) for i in valid)
        self.bits=np.zeros((len(self.xy),N//8),dtype=np.uint8)
        self.update(np.arange(N//2))

    def update(self,ids):
        zones=self.z[ids]
        for z in np.unique(zones):
            a=ids[zones==z]
            np.bitwise_or.at(self.bits[z],a//8,(1<<(a%8)).astype(np.uint8))

    def mask(self,z):
        point=self.xy[z]
        ids=np.fromiter(self.tree.intersection((*(point-3),*(point+3))),dtype=np.int64)
        inside=ids[np.sum((self.xy[ids]-point)**2,axis=1)<=9.]
        return np.bitwise_or.reduce(self.bits[inside],axis=0)

    def serve(self,index,queries,qi,truth,b):
        ids,prep,query=[],[],[]
        for i,q in zip(qi,queries,strict=True):
            z=self.qz[i]
            st=now()
            bits=self.mask(z)
            selector=faiss.IDSelectorBitmap(N,faiss.swig_ptr(bits))
            prep.append(elapsed(st))
            param=faiss.SearchParametersIVF()
            param.nprobe=int(b)
            param.sel=selector
            st=now()
            _,got=index.search(q[None],10,params=param)
            query.append(elapsed(st))
            ids.append(got[0].tolist())
        hits=sum(len(set(a)&set(g)) for a,g in zip(ids,truth,strict=True))
        return dict(ids=ids,prep=prep,search=query,hits=hits)


def timed(d,w,seed,policy,spatial):
    x=d['vectors']
    base=np.arange(N//2)
    st=now()
    obj=Index(x,base,policy,seed)
    zones=Zones(d) if spatial else None
    build=elapsed(st)
    events=[]
    for t,e in enumerate(w,1):
        n=e['active']
        assert n==500000+100000*t
        a=np.arange(n)
        new=a[-100000:]
        st=now()
        obj.idx.add_with_ids(x[new],new)
        insert=elapsed(st)
        update=maintenance=0.
        if spatial:
            st=now()
            zones.update(new)
            update=elapsed(st)
        if t%2==0 and policy=='ivf_rebuilt':
            st=now()
            obj.refresh(a)
            maintenance=elapsed(st)
        assert obj.idx.ntotal==n
        qi=np.array(e['qi' if spatial else 'query_indices'])
        q=d['queries' if spatial else 'query_vectors'][qi]
        truth=e['truth']
        def serve(part,b):
            if spatial:
                return zones.serve(obj.idx,q[part],qi[part],truth[part],b)
            return measure(obj.idx,q[part],truth[part],int(b))
        val={}
        for b in GRID:
            val[str(b)]=serve(slice(256),b)
            if val[str(b)]['hits']>=2558:
                break
        margin=min(128,b*2)
        budgets=[margin]
        if not spatial:
            low=next((int(k) for k,r in val.items() if r['hits']>=2535),128)
            budgets=np.random.default_rng(48000+seed*100+t).permutation(sorted({4,low,b,margin}))
        test={str(p):serve(slice(256,None),p) for p in budgets}
        if spatial:
            for z,h in e['masks'].items():
                assert sha(zones.mask(int(z)))==h
        events.append(dict(insert=insert,selector=update,maintenance=maintenance,
                           validation=val,margin=margin,test=test[str(margin)]))
    if spatial:
        zones.tree.close()
    return dict(seed=seed,policy=policy,build=build,events=events)


def main(out,cache):
    out.mkdir(parents=True,exist_ok=True)
    script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    faiss.omp_set_num_threads(1)
    with threadpool_limits(1):
        for spatial in [True,False]:
            city='tlc' if spatial else 'divvy'
            d=spatial_input() if spatial else data('divvy',cache)
            if spatial:
                for seed in range(3):
                    wp=out/f'tlc_{seed}_truth.json.gz'
                    if not wp.exists():
                        dump(wp,dict(events=spatial_truth(d,seed),source=script))
                    assert load(wp)['source']==script
            for rep in range(1 if spatial else 3):
                for seed in range(3):
                    if spatial:
                        w=load(out/f'tlc_{seed}_truth.json.gz')
                    else:
                        w=load(FRESH/f'workload_divvy_{seed}_observed.json.gz')
                        assert w['x_sha256']==sha(d['vectors']) and w['query_sha256']==sha(d['query_vectors'])
                    for pos,policy in enumerate(POLICIES[::(-1)**(seed+rep)]):
                        p=out/f'{city}_{seed}_{rep}_{policy}.json.gz'
                        if p.exists():
                            assert load(p)['source']==script
                            continue
                        start=time.time()
                        r=timed(d,w['events'],seed,policy,spatial)
                        r.update(start=start,finish=time.time(),source=script,position=pos,rep=rep,city=city,
                                 python=platform.python_version(),numpy=np.__version__,faiss=faiss.__version__,
                                 threads=faiss.omp_get_max_threads())
                        dump(p.with_suffix('.tmp'),r)
                        p.with_suffix('.tmp').replace(p)
                        print(p.name,round(r['finish']-start,2),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--cache',type=Path,required=True)
    opt=cli.parse_args()
    main(opt.out,opt.cache)
