"""Global one-pass trip requests with paired orders and a prespecified calibration margin."""
import argparse, hashlib, json, platform
from pathlib import Path
import faiss
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from run_operational import ROOT, Index, fixture, now, elapsed, dump, load, sha

OUT = ROOT/'results/fresh_v4'
GRID = [1,2,4,8,16,32,64,128]
POLICIES = ['ivf_fixed','ivf_warm','ivf_partial','ivf_rebuilt']
RULES = ['0.99','0.999','margin']
def data(city,cache):
    if city=='tlc':
        d = fixture(100000)
        return dict(vectors=d['vectors'],query_vectors=d['queries'],time=d['completion_s'],query_time=d['query_completion_s'],
                    source=d['source_ids'],query_source=d['query_source_ids'])
    with np.load(cache/'divvy-v4.npz') as z:
        arrays = {k:z[k] for k in z.files}
    assert {k:sha(v) for k,v in arrays.items()}==json.loads((ROOT/'data/divvy-v4-manifest.json').read_text())['arrays']
    return arrays

def schedule(d,seed,order):
    n = len(d['vectors'])
    ids = np.arange(n,dtype=np.int64)
    if order=='shuffled':
        np.random.default_rng(46000+seed).shuffle(ids[n//2:])
    used = np.zeros(len(d['query_time']),bool)
    for t in range(1,6):
        end = n//2+t*(n//10)
        watermark = int(d['time'][end-1])
        pool = np.flatnonzero((d['query_time']<=watermark)& ~used)
        qi = np.random.default_rng(41000+100*seed+t).choice(pool,1280,replace=False)
        used[qi]=True
        yield t,ids[:end],qi,watermark

def measure(index,queries,truth,b):
    index.nprobe=int(b)
    ids,counts,times = [],[],[]
    for start in range(0,len(queries),128):
        batch = queries[start:start+128]
        faiss.cvar.indexIVF_stats.reset()
        st=now()
        _,got = index.search(batch,10)
        times.append(elapsed(st))
        counts.append(int(faiss.cvar.indexIVF_stats.ndis))
        ids.extend(got.tolist())
    hits=sum(len(set(a).intersection(t)) for a,t in zip(ids,truth))
    return dict(ids=ids,ms=times,ndis=counts,hits=hits)

def process(city,cache):
    d = data(city,cache)
    x = d['vectors']
    n=len(x)
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert len(np.unique(np.r_[d['source'],d['query_source']]))==n+20000
    assert np.all(np.diff(d['time'])>=0)
    for seed in range(3):
        for order in ['observed','shuffled']:
            tag=f'{city}_{seed}_{order}'
            wp=OUT/f'workload_{tag}.json.gz'
            batches=list(schedule(d,seed,order))
            if wp.exists():
                w=load(wp)
                assert w['x_sha256']==sha(x) and w['query_sha256']==sha(d['query_vectors'])
            else:
                events=[]
                for t,active,qi,watermark in batches:
                    # The exact tree takes sorted ids in both histories. The verifier
                    # checks exhaustive float64 distances independently.
                    ids=np.sort(active)
                    tree=cKDTree(x[ids])
                    _,loc=tree.query(d['query_vectors'][qi],k=10,eps=0,workers=4)
                    truth=ids[loc]
                    events.append(dict(round=t,active=len(active),active_sha256=sha(active),watermark=watermark,query_indices=qi.tolist(),truth=truth.tolist()))
                    del tree
                w=dict(city=city,seed=seed,order=order,x_sha256=sha(x),query_sha256=sha(d['query_vectors']),events=events)
                dump(wp,w)
            for policy in np.random.default_rng(seed+1701).permutation(POLICIES):
                dest=OUT/f'run_{tag}_{policy}.json.gz'
                if dest.exists():
                    assert load(dest)['source_sha256']==source
                    continue
                st=now()
                obj=Index(x,np.arange(n//2),policy,seed)
                build=elapsed(st)
                events=[]
                for (t,active,qi,mark),state in zip(batches,w['events'],strict=True):
                    assert state['active_sha256']==sha(active) and state['query_indices']==qi.tolist()
                    new=active[-(n//10):]
                    st=now()
                    obj.idx.add_with_ids(x[new],new)
                    insert=elapsed(st)
                    maintenance=0.
                    detail={}
                    if t%2==0 and policy!='ivf_fixed':
                        st=now()
                        detail=obj.refresh(active)
                        maintenance=elapsed(st)
                    assert obj.idx.ntotal==len(active)
                    truth=state['truth']
                    q=d['query_vectors'][qi]
                    val={}
                    chosen={}
                    for b in GRID:
                        val[str(b)]=measure(obj.idx,q[:256],truth[:256],b)
                        for rule in RULES[:2]:
                            if val[str(b)]['hits']>=float(rule)*2560:
                                chosen.setdefault(rule,b)
                        if '0.999' in chosen:break
                    feasible={rule:rule in chosen for rule in RULES[:2]}
                    for rule in RULES[:2]:chosen.setdefault(rule,128)
                    chosen['margin']=min(128,chosen['0.999']*2)
                    test={}
                    for b in np.random.default_rng(48000+seed*100+t).permutation(sorted(set(chosen.values())|{4})):
                        test[str(b)]=measure(obj.idx,q[256:],truth[256:],b)
                    events.append(dict(round=t,insert_ms=insert,maintenance_ms=maintenance,refresh=detail,validation=val,feasible=feasible,chosen=chosen,test=test))
                dump(dest,dict(city=city,seed=seed,order=order,policy=policy,source_sha256=source,build_ms=build,events=events))
                print(tag,policy,round(sum(e['insert_ms']+e['maintenance_ms']+sum(sum(t['ms']) for t in e['test'].values()) for e in events)/1000,2),'s + validation',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--city',choices=['tlc','divvy','both'],default='both')
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    faiss.omp_set_num_threads(1)
    (OUT/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),faiss=faiss.__version__,numpy=np.__version__,threads=1,oracle_workers=4,grid=GRID,rules=RULES,policies=POLICIES,batch=128,validation=256,test=1024,seeds=[0,1,2],kernel=hashlib.sha256((ROOT/'scripts/run_operational.py').read_bytes()).hexdigest()),indent=2))
    with threadpool_limits(1):
        for city in (['tlc','divvy'] if args.city=='both' else [args.city]):process(city,args.cache)
