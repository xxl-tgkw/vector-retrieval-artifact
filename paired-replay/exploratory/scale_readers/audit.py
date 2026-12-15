"""Check matched queries, exact neighbors, costs, and client measurements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from study import HERE, ROOT, inputs, load, sha, SIZES, CITIES, METHODS, SEEDS
from check_oracles_v4 import check_batch


def save_csv(folder, name, rows):
    with (folder/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(ids, gt, end):
    ids = np.asarray(ids)
    assert ids.shape == gt.shape
    assert np.all((ids>=0)&(ids<end)) and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    return (ids[:,:,None]==gt[:,None,:]).any(axis=2).sum(axis=1)


def check_call(call, gt, end):
    h = score(call["ids"],gt,end)
    assert h.sum()==call["hits"]
    assert len(call["ms"])==len(call["ndis"])==len(h)//128
    assert min(call["ms"])>0 and min(call["ndis"])>0
    return h


def service(run, w, city, n, seed, method, source):
    if source=="v4":
        assert run["city"]==city and run["order"]=="observed"
    else:
        assert run["n"]==n
    assert run["seed"]==seed and run["policy"]==method
    assert len(run["events"])==5
    per_round=[]
    N=0
    for t,(s,e) in enumerate(zip(w,run["events"],strict=True),1):
        assert s["active"]==n//2+t*n//10
        assert e["insert_ms"]>0
        if method=="ivf_rebuilt" and t in [2,4]:
            assert e["maintenance_ms"]>0
        else:
            assert e["maintenance_ms"]==0
        gt=np.asarray(s["truth"])
        val=e["validation"]
        assert list(map(int,val))==[2**i for i in range(len(val))]
        for b,v in val.items():
            h=check_call(v,gt[:256],s["active"])
            N+=256
            if h.sum()*1000>=999*2560:
                break
        feasible=bool(h.sum()*1000>=999*2560)
        assert int(b)==max(map(int,val)) and (feasible or int(b)==128)
        k=min(128,2*int(b))
        if source=="v4":
            assert e["chosen"]["margin"]==k
            test=e["test"][str(k)]
        else:
            assert e["selected"]==int(b) and e["budget"]==k
            test=e["test"]
        hits=check_call(test,gt[256:],s["active"])
        N+=1024
        per_round.append((e["insert_ms"]+e["maintenance_ms"], sum(sum(a["ms"]) for a in val.values()),feasible,test,hits))
    costs=[]
    for block in range(1,9):
        queries=128*block
        u=sum(r[0] for r in per_round)
        v=sum(r[1] for r in per_round)
        q=sum(sum(r[3]["ms"][:block]) for r in per_round)
        ndis=sum(sum(r[3]["ndis"][:block]) for r in per_round)
        worst=min(int(r[4][:queries].sum())/(queries*10) for r in per_round)
        ok=all(r[2] for r in per_round) and worst>=.999
        costs.append(dict(origin=source,city=city,size=n,seed=seed,method=method,requests_per_update=queries,
                          qualified=ok,worst=worst,insert_maint_ms=u,query_ms=q,C_ms=u+q,CV_ms=u+q+v,ndis=ndis))
    clients=[]
    if source!="v4":
        assert sorted(x["workers"] for x in run["readers"])==[1,4]
        outputs=[]
        for row in run["readers"]:
            h=score(row["ids"],gt[256:],n)
            N+=len(h)
            times=np.asarray(row["latency_ns"])
            assert times.shape==(1024,) and min(times)>0 and row["elapsed_ns"]>=max(times)
            outputs.append(row["ids"])
            clients.append(dict(city=city,size=n,method=method,seed=seed,workers=row["workers"],
                                qps=1024*1e9/row["elapsed_ns"],p95_ms=float(np.percentile(times,95)/1e6),
                                recall=float(h.sum()/10240),same_as_batch=row["ids"]==test["ids"]))
        assert outputs[0]==outputs[1]
    return costs,clients,N


def summarize(costs,clients):
    pairs=[]
    for row in costs:
        if row["method"]!=METHODS[0]:continue
        keys=["origin","city","size","seed","requests_per_update"]
        pid={k:row[k] for k in keys}
        b,=[b for b in costs if b["method"]==METHODS[1] and all(b[k]==v for k,v in pid.items())]
        pairs.append(dict(**pid,both=bool(row["qualified"] and b["qualified"]),
                          added_update_ms=b["insert_maint_ms"]-row["insert_maint_ms"],
                          saved_search_ms=row["query_ms"]-b["query_ms"],
                          delta_C_ms=b["C_ms"]-row["C_ms"],delta_CV_ms=b["CV_ms"]-row["CV_ms"],
                          ratio_C=b["C_ms"]/row["C_ms"],ratio_scans=b["ndis"]/row["ndis"]))
    for origin in ("v4","matched"):
        for city in CITIES:
            for size in SIZES:
                for count in (128,256,512,768,1024):
                    group=[p for p in pairs if (p["origin"],p["city"],p["size"],p["requests_per_update"])==(origin,city,size,count)]
                    if not group:continue
                    assert len(group)==3
                    a=[p for p in group if p["both"]]
                    print(origin,city,size,count, "eligible",len(a),"wins C and CV",sum(p["delta_C_ms"]<0 for p in a),sum(p["delta_CV_ms"]<0 for p in a),
                          "mean extra / savings",round(mean(x["added_update_ms"] for x in group),1),round(mean(x["saved_search_ms"] for x in group),1),
                          "C ratios", [round(x["ratio_C"],3) for x in group])
    for city in CITIES:
        for size in SIZES:
            for method in METHODS:
                v=[r for r in clients if (r["city"],r["size"],r["method"])==(city,size,method)]
                print(city,size,method,'median QPS and median p95 by workers',
                      [(w,round(median(x["qps"] for x in v if x["workers"]==w)),round(median(x["p95_ms"] for x in v if x["workers"]==w),4)) for w in [1,4]],'minimum recall',min(x['recall'] for x in v))
    return pairs


def main(cache,folder,jobs):
    log=folder/"logs"
    oracle=ties=returns=legacy=0
    costs=[];clients=[]
    old=ROOT/"results/fresh_v4"
    hashes=json.loads((ROOT/"results/fresh-v4-verification.json").read_text())["files"]
    def read_old(fn):
        path=old/f"{fn}.json.gz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
        return load(path)
    with ThreadPoolExecutor(jobs) as pool:
        for city in CITIES:
            ds=inputs(city,cache)
            for seed in SEEDS:
                panels={}
                for n in SIZES:
                    d=ds[n]
                    tag=f"{city}_{n}_{seed}"
                    w=load(log/f"{tag}_workload.json.gz")
                    assert w["arrays"]=={k:sha(v) for k,v in d.items()}
                    used=set()
                    for t,s in enumerate(w["rounds"],1):
                        end=n//2+t*n//10
                        assert end==s["active"] and s["watermark"]==d["time"][end-1]
                        qi=np.array(s["qi"])
                        assert len(qi)==len(set(qi))==1280 and not used.intersection(qi)
                        assert np.all(d["query_time"][qi]<=s["watermark"])
                        np.testing.assert_array_equal(qi,panels.setdefault(t,qi))
                        used.update(qi)
                        gt=np.array(s["truth"])
                        assert gt.shape==(1280,10) and (gt>=0).all() and (gt<end).all()
                        assert (np.diff(np.sort(gt),axis=1)>0).all()
                        x=d["vectors"][:end].astype(float)
                        q=d["query_vectors"][qi].astype(float)
                        futures=[pool.submit(check_batch,x,q[i:i+8],gt[i:i+8]) for i in range(0,len(q),8)]
                        ties+=sum(f.result() for f in futures)
                        oracle+=len(qi)
                    for method in METHODS:
                        a,b,c=service(load(log/f"{tag}_{method}.json.gz"),w["rounds"],city,n,seed,method,"matched")
                        costs.extend(a);clients.extend(b);returns+=c
                    print("checked",tag,"truth queries",oracle,flush=True)
                size=100000 if city=="tlc" else 1000000
                tag=f"{city}_{seed}_observed"
                w=read_old("workload_"+tag)
                for method in METHODS:
                    a,_,c=service(read_old(f"run_{tag}_{method}"),w["events"],city,size,seed,method,"v4")
                    costs.extend(a);legacy+=c
    assert oracle==76800 and len(clients)==48 and len(costs)==288
    pairs=summarize(costs,clients)
    save_csv(folder,"costs.csv",costs)
    save_csv(folder,"pairs.csv",pairs)
    save_csv(folder,"readers.csv",clients)
    status=dict(verified=True,matched_runs=24,matched_states=60,exact_queries=oracle,ties=ties,
                returned_rows=returns,v4_rechecked_rows=legacy,reader_blocks=48,
                identical_readers=True,identical_to_batch=sum(x["same_as_batch"] for x in clients))
    print(status)
    (folder/"audit.json").write_text(json.dumps(status,indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--folder",type=Path,default=HERE)
    ap.add_argument("--jobs",type=int,default=5)
    args=ap.parse_args()
    main(args.cache,args.folder,args.jobs)
