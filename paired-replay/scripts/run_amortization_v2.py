"""Measured finite-horizon amortization with native CrackIVF, fresh quality calibration.

Prespecified 32768-request frozen-corpus tail; repeated 512-query panel is not
population replication. Native candidate k=10 in deployment, k=1000 adaptation
charged symmetrically to both paths. No extrapolation substitutes for replay.
"""
import os,sys,time,json,hashlib,argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(os.environ.get('CRACK_SOURCE_DIR','/dev/shm/uvr-sstd-crack'))
sys.path[:0]=[str(SOURCE/'python'),str(SOURCE/'main_code')]
import faiss
from CrackIVF import CrackIVF
from run_operational import fixture,exact,dump,load,now,elapsed
class TLC(CrackIVF):
 def get_dynamic_nprobe(self):return min(4,self.index.nlist)
def search(index,q,k):
 faiss.cvar.indexIVF_stats.reset();st=now();D,I=index.search(q,k);ms=elapsed(st)
 return I[:,:10].tolist(),ms,int(faiss.cvar.indexIVF_stats.ndis)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--tail-requests',type=int,default=32768);args=parser.parse_args();horizon=args.tail_requests
 out=ROOT/'results'/('amortization_v2' if horizon==32768 else f'amortization_{horizon}_v2');out.mkdir(exist_ok=True);faiss.omp_set_num_threads(1)
 (out/'environment.json').write_text(json.dumps(dict(commit='d16c8c20734f009371efa3be03a9b1319ea0aa41',threads=1,
  initial_lists=128,adaptation_queries=4096,validation_queries=256,unique_test_queries=512,tail_requests=horizon,batch=128,
  floors=[.95,.99,.999],deployment_k=10,adaptation_internal_k=1000,
  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  boundary='frozen 100k TLC corpus; repeated requests model demand, not independent queries; full unmodified upstream cost estimator uses its published 16-thread calibration'),indent=2))
 d=fixture(100000);x=d['vectors'];allids=np.arange(len(x),dtype=np.int64)
 with threadpool_limits(1):
  for seed in range(3):
   dest=out/f'run_{seed}.json.gz'
   if dest.exists():continue
   rng=np.random.default_rng(20261214+seed)
   training=np.sort(rng.choice(len(d['queries']),4096,replace=False))
   panel=rng.choice(np.setdiff1d(np.arange(len(d['queries'])),training),768,replace=False)
   truth,_,_=exact(x,allids,d['queries'][panel],d['pickup_xy_km'],d['query_pickup_xy_km'][panel],None)
   obj=TLC(nlist=128,default_nprobe=4,niter=20,max_pts=256,seed=seed,metric='euclidean',dbname='TLC2025',nthreads=1,
    alpha=.5,cv_max=2,min_pts=2,pts_crack_thr=64,size_prcnt_low=10,size_prcnt_high=90)
   st=now();obj.add(x);build=elapsed(st);fixed=faiss.clone_index(obj.index);fixed.nprobe=4;adapt=[]
   for start in range(0,4096,32):
    q=d['queries'][training[start:start+32]]
    # Alternate invocation order across batches to reduce order/cache bias.
    if (start//32+seed)%2:
     st=now();_D,_I,_T=obj.search(q,k=10);a=elapsed(st);_i,f,_n=search(fixed,q,1000)
    else:
     _i,f,_n=search(fixed,q,1000);st=now();_D,_I,_T=obj.search(q,k=10);a=elapsed(st)
    adapt.append(dict(adapted_ms=a,initial_ms=f))
   structures={'initial':fixed,'adapted':obj.index};calibration={}
   for name,index in structures.items():
    grid={}
    for b in rng.permutation([1,2,4,8,16,32,64,128]):
     index.nprobe=min(int(b),index.nlist);got,ms,ndis=search(index,d['queries'][panel[:256]],10)
     grid[str(b)]=dict(ids=got,ms=ms,ndis=ndis,recall=[len(set(a)&set(t))/10 for a,t in zip(got,truth[:256])])
    calibration[name]=dict(nlist=int(index.nlist),grid=grid)
   tails={}
   for floor in [.95,.99,.999]:
    selected={};logs={name:[] for name in structures}
    for name,index in structures.items():
     grid=calibration[name]['grid'];ok=[int(b) for b,v in grid.items() if np.mean(v['recall'])+1e-12>=floor]
     selected[name]=min(ok) if ok else max(map(int,grid));index.nprobe=min(selected[name],index.nlist)
    for start in range(0,horizon,128):
     pos=np.arange(start,start+128)%512;qi=panel[256+pos]
     for name in rng.permutation(list(structures)):
      got,ms,ndis=search(structures[name],d['queries'][qi],10)
      logs[name].append(dict(offset=start,query_indices=qi.tolist(),ids=got,ms=ms,ndis=ndis,
       recall=[len(set(a)&set(truth[256+j]))/10 for a,j in zip(got,pos)]))
    tails[str(floor)]=dict(selected_budgets=selected,logs=logs)
   # Common scan-work sensitivity: fixed nprobe16 sets the reference; select
   # nearest validation ndis, then report held-out recall/work, never equalize probes.
   fixed_ref=calibration['initial']['grid']['16']['ndis'];matched={}
   for name,index in structures.items():
    trial=[]
    if name=='initial':b='16'
    else:
     low,high=1,int(index.nlist)
     while low<=high:
      mid=(low+high)//2;index.nprobe=mid
      _ids,_ms,_ndis=search(index,d['queries'][panel[:256]],10)
      trial.append(dict(budget=mid,validation_ndis=_ndis,validation_ms=_ms))
      if _ndis<fixed_ref:low=mid+1
      else:high=mid-1
     b=str(min(trial,key=lambda t:abs(t['validation_ndis']-fixed_ref))['budget'])
    index.nprobe=min(int(b),index.nlist)
    got,ms,ndis=search(index,d['queries'][panel[256:]],10)
    matched[name]=dict(budget=int(b),ids=got,ms=ms,ndis=ndis,validation_trials=trial,
     recall=[len(set(a)&set(t))/10 for a,t in zip(got,truth[256:])])
   dump(dest,dict(seed=seed,build_ms=build,training_indices=training.tolist(),panel_indices=panel.tolist(),truth=truth,
    adaptation=adapt,calibration=calibration,tails=tails,matched_work=matched,
    final_lists=int(obj.index.nlist),reorganizations=int(obj.total_reorgs),rule_counts=obj.rule_counts,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
   print('amortization seed',seed,'complete',flush=True)
if __name__=='__main__':main()
