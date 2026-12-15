"""Exploratory matched-scale replay. Keep all v4 artifacts immutable."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
import hashlib
import json
import platform
import sys
import time

import faiss
import numpy as np
import scipy
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_operational import Index, fixture, load, dump, sha, now, elapsed
from run_fresh_v4 import data, GRID, measure, schedule

SEEDS = range(3)
SIZES = (100000, 1000000)
CITIES = ("tlc", "divvy")
METHODS = ("ivf_fixed", "ivf_rebuilt")


def inputs(city, cache):
    if city == "divvy":
        full = data(city, cache)
    else:
        d = fixture(1000000)
        full = dict(vectors=d["vectors"], time=d["completion_s"], source=d["source_ids"],
                    query_vectors=d["queries"], query_time=d["query_completion_s"],
                    query_source=d["query_source_ids"])
    assert np.all(np.diff(full["time"]) >= 0)
    assert len(np.unique(np.r_[full["source"],full["query_source"]])) == 1020000
    sub = {k: np.ascontiguousarray(v[::10]) if len(v)==1000000 else v for k,v in full.items()}
    return {100000: sub, 1000000: full}


def panels(ds, seed):
    # The 100k sample has the earlier of the two completion watermarks.
    return [qi for _,_,qi,_ in schedule(ds[100000], seed, "observed")]


def truth(d, seed, queries):
    x = d["vectors"]
    n = len(x)
    rounds = []
    for t,qi in enumerate(queries, 1):
        end = n//2 + t*(n//10)
        assert np.all(d["query_time"][qi] <= d["time"][end-1])
        gt = cKDTree(x[:end]).query(d["query_vectors"][qi], k=10, eps=0, workers=4)[1]
        rounds.append(dict(active=end, watermark=int(d["time"][end-1]), qi=qi.tolist(),
                           truth=gt.tolist()))
    return dict(seed=seed, size=n, rounds=rounds, arrays={k:sha(v) for k,v in d.items()})


def readers(index, queries, warmup, nworkers):
    # Synchronous clients issue individual searches on a read-only final index.
    # Each reader warms up with validation queries. No result scoring in the timed loop.
    gate = Barrier(nworkers, timeout=120)
    def client(thread):
        faiss.omp_set_num_threads(1)
        for v in warmup[thread::nworkers]:
            index.search(v[None], 10)
        indices = np.arange(thread,len(queries),nworkers)
        got = np.empty((len(indices),10), dtype=np.int64)
        latency = np.empty(len(indices), dtype=np.int64)
        gate.wait()
        start = now()
        for i,j in enumerate(indices):
            q = queries[j:j+1]
            tic = now()
            result = index.search(q,10)[1]
            latency[i] = now()-tic
            got[i] = result[0]
        finish = now()
        return start,finish,indices,got,latency
    with ThreadPoolExecutor(nworkers) as pool:
        parts = list(pool.map(client,range(nworkers)))
    duration = max(p[1] for p in parts)-min(p[0] for p in parts)
    got = np.empty((len(queries),10), dtype=np.int64)
    times = np.empty(len(queries), dtype=np.int64)
    for _,_,indices,ids,latency in parts:
        got[indices],times[indices]=ids,latency
    return dict(workers=nworkers, elapsed_ns=duration, ids=got.tolist(), latency_ns=times.tolist())


def replay(d, w, seed, policy, first_mode):
    x = d["vectors"]
    n = len(x)
    st = now()
    obj = Index(x,np.arange(n//2),policy,seed)
    build = elapsed(st)
    events = []
    for t,s in enumerate(w["rounds"],1):
        end = s["active"]
        new = np.arange(end-n//10,end)
        st = now()
        obj.idx.add_with_ids(x[new],new)
        insert = elapsed(st)
        maint = 0.
        if policy=="ivf_rebuilt" and t in (2,4):
            st = now()
            obj.refresh(np.arange(end))
            maint = elapsed(st)
        assert obj.idx.ntotal == end
        q = d["query_vectors"][s["qi"]]
        gt = s["truth"]
        val = {}
        for b in GRID:
            val[str(b)] = measure(obj.idx,q[:256],gt[:256],b)
            if val[str(b)]["hits"]*1000 >= 999*2560:
                break
        k = min(128,2*b)
        held = measure(obj.idx,q[256:],gt[256:],k)
        events.append(dict(insert_ms=insert, maintenance_ms=maint, selected=b, budget=k,
                           validation=val, test=held))
    concurrency = []
    for workers in [first_mode,5-first_mode]:
        obs = readers(obj.idx,q[256:],q[:128],workers)
        concurrency.append(obs)
    return dict(seed=seed, policy=policy, n=n, build_ms=build, events=events, readers=concurrency)


def run(cache, out):
    faiss.omp_set_num_threads(1)
    out.mkdir(exist_ok=False, parents=True)
    env = dict(start_unix=time.time(), faiss=faiss.__version__, numpy=np.__version__,
               scipy=scipy.__version__, python=platform.python_version(), timed_threads_per_call=1,
               source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__), ROOT/"scripts/run_operational.py", ROOT/"scripts/run_fresh_v4.py"]})
    (out/"environment.json").write_text(json.dumps(env, indent=2))
    datasets = {city:inputs(city,cache) for city in CITIES}
    plan = [(city,n,seed) for city in CITIES for n in SIZES for seed in SEEDS]
    np.random.default_rng(73091).shuffle(plan)
    for i,(city,n,seed) in enumerate(plan):
        tag = f"{city}_{n}_{seed}"
        d = datasets[city][n]
        w = truth(d,seed,panels(datasets[city],seed))
        dump(out/f"{tag}_workload.json.gz", w)
        for j,policy in enumerate(METHODS[::1 if (i+seed)%2==0 else -1]):
            row = replay(d,w,seed,policy,1 if (i+j)%2==0 else 4)
            dump(out/f"{tag}_{policy}.json.gz",row)
            print(tag,policy,round(time.time()-env["start_unix"],2),flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--cache", required=True, type=Path)
    a.add_argument("--out", type=Path, default=HERE/"logs")
    args = a.parse_args()
    with threadpool_limits(1):
        run(args.cache, args.out)
