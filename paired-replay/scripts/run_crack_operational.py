"""Native CrackIVF query-triggered adaptation on frozen operational vectors.

CrackIVF is a query-aware index: this control holds the active corpus fixed
and feeds event-time query batches to its native implementation. It is not
claimed to implement physical arrival/deletion updates.
"""
import json,sys,time,hashlib,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(os.environ.get('CRACK_SOURCE_DIR','/dev/shm/uvr-sstd-crack'))
sys.path[:0]=[str(SOURCE/'python'),str(SOURCE/'main_code')]
import faiss
from CrackIVF import CrackIVF
from run_operational import fixture,load,exact,dump

class FixedProbeCrack(CrackIVF):
    """Prespecified adapter: TLC has no upstream dataset-specific probe schedule."""
    def get_dynamic_nprobe(self):
        return min(4,self.index.nlist)

def main():
    out=ROOT/'results/crack_operational_v1';out.mkdir(exist_ok=True)
    (out/'environment.json').write_text(json.dumps(dict(
        upstream='https://github.com/mageirakos/crack-ivf-vldb',
        commit='d16c8c20734f009371efa3be03a9b1319ea0aa41',
        faiss_source='custom faiss-crack built from the pinned source',
        threads=1,nlist=128,niter=20,topK=10,nprobe=4,internal_candidates=1000,
        source_sha256=hashlib.sha256((SOURCE/'main_code/CrackIVF.py').read_bytes()).hexdigest(),
        bindings_sha256=hashlib.sha256((SOURCE/'python/faiss/_swigfaiss.so').read_bytes()).hexdigest(),
        adapter='override get_dynamic_nprobe to constant 4; TLC has no upstream dataset-specific probe mapping',
        cost_model='unmodified upstream cost estimator calibrated for 16 threads; this run uses one thread',
        contract='fixed active corpus; query-triggered CrackIVF adaptation; no insert/delete API claim',
        boundary='query-aware native control, separate from event-time update experiments'),indent=2))
    faiss.omp_set_num_threads(1)
    for seed in range(3):
        existing=out/f'run_{seed}.json.gz'
        if existing.exists():
            with __import__('gzip').open(existing,'rt') as f:prior=json.load(f)
            if 'endpoint' in prior:continue
        d=fixture(100000);rng=np.random.default_rng(20261214+seed)
        base=np.arange(100000,dtype='int64')
        # Use the event-time query pool but disclose that all queries see the frozen active set.
        qidx=np.sort(rng.choice(len(d['queries']),4096,replace=False))
        q=d['queries'][qidx]
        gt,_g,_s=exact(d['vectors'],np.arange(len(d['vectors']),dtype='int64'),q,d['pickup_xy_km'],d['query_pickup_xy_km'][qidx],None)
        obj=FixedProbeCrack(nlist=128,default_nprobe=4,niter=20,max_pts=256,seed=seed,metric='euclidean',dbname='TLC2025',nthreads=1,alpha=.5,cv_max=2,min_pts=2,pts_crack_thr=64,size_prcnt_low=10,size_prcnt_high=90)
        start=time.perf_counter();obj.add(d['vectors'][base]);build=(time.perf_counter()-start)*1000
        fixed=faiss.clone_index(obj.index);fixed.nprobe=4
        events=[]
        for b in range(0,len(q),32):
            batch=q[b:b+32];truth=gt[b:b+32]
            start=time.perf_counter();_fd,fi=fixed.search(batch,1000);fixed_wall=(time.perf_counter()-start)*1000
            fi=fi[:,:10]
            start=time.perf_counter();dist,ids,timing=obj.search(batch,k=10);wall=(time.perf_counter()-start)*1000
            valid=[x for x in ids.tolist()]
            recall=[len(set(a)&set(t))/10 for a,t in zip(valid,truth)]
            events.append(dict(batch=b//32,queries=len(batch),wall_ms=wall,recall=recall,
                ids=valid,truth=truth,query_indices=qidx[b:b+32].tolist(),
                fixed_ids=fi.tolist(),fixed_wall_ms=fixed_wall,
                fixed_recall=[len(set(a)&set(t))/10 for a,t in zip(fi.tolist(),truth)],
                min_recall=float(np.min(recall)),index_nlist=int(obj.index.nlist),
                total_reorgs=int(obj.total_reorgs),total_batches=int(obj.total_batches),
                rule_counts=dict(obj.rule_counts),timings=timing))
        # Fresh endpoint requests were not observed during adaptation. The final
        # structures are frozen while validation selects their own search budget.
        panel=rng.choice(np.setdiff1d(np.arange(len(d['queries'])),qidx),256,replace=False)
        pq=d['queries'][panel]
        pg,_b,_c=exact(d['vectors'],base,pq,d['pickup_xy_km'],d['query_pickup_xy_km'][panel],None)
        endpoint={}
        for name,index in [('adapted',obj.index),('initial',fixed)]:
            grid={}
            for budget in [1,4,16,64,128,256]:
                index.nprobe=min(budget,index.nlist);top=[];role_wall={}
                for role,lo,hi in [('validation',0,128),('test',128,256)]:
                    st=time.perf_counter();_ed,ei=index.search(pq[lo:hi],1000);role_wall[role]=(time.perf_counter()-st)*1000
                    top.extend(ei[:,:10].tolist())
                grid[str(budget)]=dict(ids=top,recall=[len(set(a)&set(t))/10 for a,t in zip(top,pg)],role_wall_ms=role_wall)
            endpoint[name]=dict(nlist=int(index.nlist),budgets=grid)
        dump(out/f'run_{seed}.json.gz',dict(seed=seed,build_ms=build,corpus=len(base),
            query_count=len(q),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),events=events,
            endpoint=dict(query_indices=panel.tolist(),validation_count=128,truth=pg,indexes=endpoint,
                contract='structures frozen after adaptation; fresh held-out panel; native 1000-candidate calls; per-family validation selection; no further adaptation')))
        print('CrackIVF seed',seed,'done',flush=True)

if __name__=='__main__':main()
