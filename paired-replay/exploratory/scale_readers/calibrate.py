"""Post-hoc final-round sensitivity on Chicago. Keep v4 test IDs and earlier budgets."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import median

import faiss
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from study import HERE, ROOT, SEEDS, METHODS, GRID, Index, data, dump, load, sha, measure
from audit import check_batch, check_call, save_csv

DRAWS = 16
OLD = ROOT / "results/fresh_v4"


def old_log(name):
    path = OLD / (name + ".json.gz")
    hashes = json.loads((ROOT / "results/fresh-v4-verification.json").read_text())["files"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
    return load(path)["events"]


def cohort(seed, folder):
    w = old_log(f"workload_divvy_{seed}_observed")
    m = load(folder / "logs" / f"divvy_1000000_{seed}_workload.json.gz")["rounds"]
    for a, b in zip(w[:4], m[:4], strict=True):
        assert a["query_indices"] == b["qi"] and a["truth"] == b["truth"]
    return w, m


def compare(seed, folder, w, m, policy):
    old = old_log(f"run_divvy_{seed}_observed_{policy}")
    new = load(folder / "logs" / f"divvy_1000000_{seed}_{policy}.json.gz")["events"]
    for a, b in zip(old[:4], new[:4], strict=True):
        k = a["chosen"]["margin"]
        assert k == b["budget"]
        for field in ("ids", "ndis", "hits"):
            assert a["test"][str(k)][field] == b["test"][field]
    left, right = w[-1]["query_indices"], m[-1]["qi"]
    return dict(seed=seed, policy=policy, matching_positions=sum(a == b for a,b in zip(left,right)),
                same_val_ids=len(set(left[:256]) & set(right[:256])),
                same_test_ids=len(set(left[256:]) & set(right[256:])),
                original_val4_misses=2560-old[-1]["validation"]["4"]["hits"],
                matched_val4_misses=2560-new[-1]["validation"]["4"]["hits"],
                original_budget=old[-1]["chosen"]["margin"], matched_budget=new[-1]["budget"])


def generate(d, folder, dest):
    dest.mkdir(exist_ok=False)
    x = d["vectors"]
    tree = cKDTree(x)
    for seed in SEEDS:
        w, m = cohort(seed, folder)
        exclude = {i for r in w for i in r["query_indices"]} | {i for r in m for i in r["qi"]}
        valid = np.flatnonzero(d["query_time"] <= w[-1]["watermark"])
        qi = np.random.default_rng(91210+seed).choice(np.setdiff1d(valid, list(exclude)), (DRAWS,256), replace=False)
        gt = tree.query(d["query_vectors"][qi], k=10, eps=0, workers=4)[1]
        test = d["query_vectors"][w[-1]["query_indices"][256:]]
        runs = {}
        for policy in METHODS[::1 if seed % 2 == 0 else -1]:
            old = old_log(f"run_divvy_{seed}_observed_{policy}")
            obj = Index(x, np.arange(500000), policy, seed)
            for t in range(1,6):
                end = 500000 + t*100000
                ids = np.arange(end-100000, end)
                obj.idx.add_with_ids(x[ids], ids)
                if policy == "ivf_rebuilt" and t in (2,4):
                    obj.refresh(np.arange(end))
            draws = []
            budgets = {old[-1]["chosen"]["margin"]}
            for indices, truth in zip(qi,gt):
                val = []
                for b in GRID:
                    val.append(measure(obj.idx, d["query_vectors"][indices], truth, b))
                    if val[-1]["hits"] >= 2558:
                        break
                budgets.add(min(128,2*b))
                draws.append(val)
            tests = {str(k):[] for k in sorted(budgets)}
            rng = np.random.default_rng(92735+seed)
            for _ in range(3):
                for k in rng.permutation(sorted(budgets)):
                    tests[str(k)].append(measure(obj.idx, test, w[-1]["truth"][256:], k))
            runs[policy] = dict(draws=draws, tests=tests)
            print(seed, policy, sorted(budgets), flush=True)
        dump(dest / f"{seed}.json.gz", dict(qi=qi.tolist(), truth=gt.tolist(), runs=runs,
             x_sha=sha(x), query_sha=sha(d["query_vectors"])))


def verify(d, folder, dest, jobs):
    rows, diff = [], []
    ties = 0
    x = d["vectors"].astype(float)
    for seed in SEEDS:
        w, m = cohort(seed, folder)
        log = load(dest / f"{seed}.json.gz")
        assert log["x_sha"] == sha(d["vectors"]) and log["query_sha"] == sha(d["query_vectors"])
        indices = np.array(log["qi"])
        assert indices.shape == (DRAWS,256) and len(set(indices.flat)) == indices.size
        assert np.all(d["query_time"][indices] <= w[-1]["watermark"])
        assert not set(indices.flat).intersection(i for r in w for i in r["query_indices"])
        assert not set(indices.flat).intersection(i for r in m for i in r["qi"])
        q = d["query_vectors"][indices.ravel()].astype(float)
        gt = np.array(log["truth"]).reshape(-1,10)
        assert gt.shape == (len(q),10) and np.all((gt>=0) & (gt<len(x)))
        assert np.all(np.diff(np.sort(gt, axis=1),axis=1)>0)
        with ThreadPoolExecutor(jobs) as pool:
            jobs_q = [pool.submit(check_batch,x,q[i:i+8],gt[i:i+8]) for i in range(0,len(q),8)]
            ties += sum(f.result() for f in jobs_q)
        paired = [dict(seed=seed, panel=i) for i in range(DRAWS)]
        for policy in METHODS:
            diff.append(compare(seed,folder,w,m,policy))
            old = old_log(f"run_divvy_{seed}_observed_{policy}")
            run = log["runs"][policy]
            v4 = old[-1]["test"][str(old[-1]["chosen"]["margin"])]
            for k,trials in run["tests"].items():
                assert len(trials) == 3
                for test in trials:
                    check_call(test,np.asarray(w[-1]["truth"][256:]),len(x))
                    for field in ("ids","hits","ndis"):
                        assert test[field] == trials[0][field]
                        if int(k) == old[-1]["chosen"]["margin"]:
                            assert test[field] == v4[field]
            prefix = [e["test"][str(e["chosen"]["margin"])] for e in old[:4]]
            assert all(t["hits"]>=10230 for t in prefix)
            base_ms = sum(e["insert_ms"]+e["maintenance_ms"] for e in old) + sum(sum(t["ms"]) for t in prefix)
            assert len(run["draws"])==DRAWS
            for i,vals in enumerate(run["draws"]):
                for j,val in enumerate(vals):
                    hits = check_call(val,gt[256*i:256*(i+1)],len(x))
                    if hits.sum() >= 2558:
                        break
                assert j+1==len(vals) and hits.sum()>=2558
                k = min(128,2*GRID[j])
                trials = run["tests"][str(k)]
                p = policy[4:]
                paired[i][p+"_budget"] = k
                paired[i][p+"_hits"] = trials[0]["hits"]
                paired[i][p+"_scans"] = sum(trials[0]["ndis"])
                paired[i][p+"_last_ms"] = median(sum(t["ms"]) for t in trials)
                paired[i][p+"_hybrid_ms"] = base_ms+paired[i][p+"_last_ms"]
        for r in paired:
            r["both"] = min(r["fixed_hits"],r["rebuilt_hits"])>=10230
            r["delta_hybrid_ms"] = r["rebuilt_hybrid_ms"]-r["fixed_hybrid_ms"]
        print(seed,Counter((r["fixed_budget"],r["rebuilt_budget"],r["both"],round(r["delta_hybrid_ms"],1)) for r in paired))
        rows.extend(paired)
    save_csv(folder,"panel_change.csv",diff)
    save_csv(folder,"calibration.csv",rows)
    print("checked",len(rows)*256,"validation queries, ties",ties)
    print(*diff, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--folder",type=Path,default=HERE)
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    dest = args.folder / "calibration_logs"
    faiss.omp_set_num_threads(1)
    with threadpool_limits(1):
        d = data("divvy",args.cache)
        if not args.verify_only:
            generate(d,args.folder,dest)
        verify(d,args.folder,dest,args.jobs)
