"""Independent exhaustive float64 check of fresh replay states and top-ten boundaries."""
import argparse, hashlib, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from run_operational import ROOT, load, sha
from run_fresh_v4 import data, OUT

def check_batch(x,q,targets):
    # Reject a selected neighbor if ANY unselected point is closer.
    dd=cdist(q,x,'sqeuclidean')
    rows=np.arange(len(q))[:,None]
    boundary=dd[rows,targets].max(axis=1)
    dd[rows,targets]=np.inf
    nxt=dd.min(axis=1)
    assert np.all(nxt>=boundary-1e-12),float(np.min(nxt-boundary))
    return int(np.count_nonzero(np.abs(nxt-boundary)<=1e-12))

def verify(city,cache,jobs):
    d=data(city,cache)
    n=len(d['vectors'])
    assert (city,n,d['vectors'].shape[1]) in [('tlc',100000,12),('divvy',1000000,16)]
    assert np.unique(np.r_[d['source'],d['query_source']]).size==n+20000
    assert np.all(np.diff(d['time'])>=0)
    states=ties=checked=0
    hashes={}
    with ThreadPoolExecutor(jobs) as pool:
        for seed in range(3):
            paired={}
            for order in ['observed','shuffled']:
                p=OUT/f'workload_{city}_{seed}_{order}.json.gz'
                w=load(p)
                hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
                assert (w['city'],w['seed'],w['order'])==(city,seed,order)
                assert w['x_sha256']==sha(d['vectors']) and w['query_sha256']==sha(d['query_vectors'])
                assert len(w['events'])==5
                perm=np.arange(n)
                if order=='shuffled':
                    np.random.default_rng(46000+seed).shuffle(perm[n//2:])
                seen=set()
                for t,event in enumerate(w['events'],1):
                    k=n//2+t*(n//10)
                    assert event['round']==t and event['active']==k
                    assert event['active_sha256']==sha(perm[:k])
                    assert event['watermark']==d['time'][k-1]
                    qi=np.array(event['query_indices'])
                    assert len(set(qi))==len(qi)==1280 and not seen.intersection(qi)
                    eligible=np.setdiff1d(np.where(d['query_time']<=event['watermark'])[0],list(seen)).astype(np.int64)
                    np.testing.assert_array_equal(qi,np.random.default_rng(41000+100*seed+t).choice(eligible,1280,replace=False))
                    seen.update(qi)
                    np.testing.assert_array_equal(paired.setdefault(t,qi),qi)
                    assert np.all(d['query_time'][qi]<=event['watermark'])
                    gt=np.array(event['truth'])
                    assert gt.shape==(1280,10) and np.all(np.diff(np.sort(gt),axis=1)>0)
                    assert (gt>=0).all() and (gt<n).all()
                    active=np.sort(perm[:k])
                    ix=np.searchsorted(active,gt)
                    assert np.array_equal(active[ix],gt)
                    x=d['vectors'][active].astype('float64')
                    q=d['query_vectors'][qi].astype('float64')
                    futures=[pool.submit(check_batch,x,q[i:i+8],ix[i:i+8]) for i in range(0,len(q),8)]
                    ties+=sum(f.result() for f in futures)
                    states+=1
                    checked+=len(q)
                    print(city,seed,order,t,'checked',checked,flush=True)
                assert len(seen)==6400
    out=dict(status='passed',city=city,active_states=states,queries=checked,tied_boundaries=ties,source_hashes=hashes)
    (ROOT/f'results/oracle-{city}-v4.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--cache',type=Path,required=True)
    a.add_argument('--jobs',type=int,default=5)
    a.add_argument('--city',choices=['tlc','divvy','both'],default='both')
    args=a.parse_args()
    for c in (['tlc','divvy'] if args.city=='both' else [args.city]):
        verify(c,args.cache,args.jobs)
