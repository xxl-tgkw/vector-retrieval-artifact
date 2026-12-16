"""Native Quake vs Faiss: freeze structures, common k=10 single-request paths,
fresh validation/test, independent history, target and scan-budget curves.
Stock Quake exposes partitions scanned, not exact point-distance counts; those
are reported honestly and never equated to IVF ndis or a probe count.
"""
import json,hashlib
import numpy as np,torch,faiss
from threadpoolctl import threadpool_limits
from run_quake_tlc import quake,SO
from run_operational import ROOT,fixture,load,dump,Index,now,elapsed,exact

def main():
 out=ROOT/'results/quake_fair_v2';out.mkdir(exist_ok=True);torch.set_num_threads(1);torch.set_num_interop_threads(1);faiss.omp_set_num_threads(1)
 data=fixture(100000);x=data['vectors']
 (out/'environment.json').write_text(json.dumps(dict(commit='0651c88c5c71343191ef06ee4ed292cb4a01e1aa',threads=1,k=10,
  rule='freeze structures after native replay; track_hits=false; common fresh validation/test panel, per-request timers; scan counts are implementation-native, not equated',
  runner_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),bindings_sha256=hashlib.sha256(SO.read_bytes()).hexdigest()),indent=2))
 with threadpool_limits(1):
  for seed in range(3):
   dest=out/f'run_{seed}.json.gz'
   if dest.exists():continue
   w=load(ROOT/'results/tlc_100000'/f'workload_{seed}_observed.json.gz');base=np.array(w['events'][0]['active_ids'],dtype=np.int64)
   bp=quake.IndexBuildParams();bp.nlist=128;bp.niter=20;bp.metric='l2';bp.num_workers=0;bp.num_merge_workers=1;bp.use_gpu=False;bp.use_numa=False
   torch.manual_seed(seed);idx=quake.QuakeIndex();idx.build(torch.from_numpy(x[base].copy()),torch.from_numpy(base),bp)
   mp=quake.MaintenancePolicyParams();mp.window_size=64;idx.initialize_maintenance_policy(mp)
   sp=quake.SearchParams();sp.k=10;sp.num_threads=1;sp.nprobe=4;sp.recall_target=.95
   fh={name:Index(x,base,name,seed) for name in ['ivf_fixed','ivf_rebuilt']};updates=[]
   for e in w['events']:
    q=data['queries'][e['query_indices']]
    qm=0.;fm={k:0. for k in fh}
    if e['round']:
     ids=np.array(e['new_ids'],dtype=np.int64);active=np.array(e['active_ids'],dtype=np.int64)
     st=now();idx.add(torch.from_numpy(x[ids].copy()),torch.from_numpy(ids));idx.maintenance();qm=elapsed(st)
     for name,obj in fh.items():
      st=now();obj.idx.add_with_ids(x[ids],ids)
      if name=='ivf_rebuilt' and e['round']%2==0:obj.refresh(active)
      fm[name]=elapsed(st)
    for v in q:idx.search(torch.from_numpy(v[None].copy()),sp)
    updates.append(dict(round=e['round'],quake_ms=qm,faiss_ms=fm))
   used={qi for e in w['events'] for qi in e['query_indices']};pool=np.array(sorted(set(range(len(data['queries'])))-used))
   panel=np.random.default_rng(910000+seed).choice(pool,512,replace=False);q=data['queries'][panel]
   gt,_,_=exact(x,np.arange(100000),q,data['pickup_xy_km'],data['query_pickup_xy_km'][panel],None)
   tq=[torch.from_numpy(v[None].copy()) for v in q];sp.track_hits=False;sp.recall_target=-1.
   before=idx.nlist();results={};rng=np.random.default_rng(seed+888)
   for name in rng.permutation(['quake','ivf_fixed','ivf_rebuilt']):
    grids={}
    for budget in list(rng.permutation([1,2,4,8,16,32,64,128]))+['full']:
     found=[];times=[];work=[]
     effective=int(idx.nlist()) if name=='quake' else 128
     effective=effective if budget=='full' else int(budget)
     if name=='quake':sp.nprobe=effective
     else:fh[name].idx.nprobe=effective
     for j in range(len(q)):
      if name=='quake':
       st=now();r=idx.search(tq[j],sp);ms=elapsed(st);got=r.ids[0].tolist()
       # Official timing object exposes actual partition count only.
       info=r.timing_info;scan=int(info.partitions_scanned)
      else:
       faiss.cvar.indexIVF_stats.reset();st=now();_d,ii=fh[name].idx.search(q[j][None],10);ms=elapsed(st);got=ii[0].tolist();scan=int(faiss.cvar.indexIVF_stats.ndis)
      found.append(got);times.append(ms);work.append(scan)
     grids[str(budget)]=dict(ids=found,query_ms=times,work=work,
      work_unit='partitions_scanned' if name=='quake' else 'vector_distance_evaluations',
      effective_nprobe=effective,guaranteed_full_corpus_scan=(budget=='full'),recall=[len(set(a)&set(t))/10 for a,t in zip(found,gt)])
    results[name]=grids
   assert before==idx.nlist() and idx.ntotal()==100000
   dump(dest,dict(seed=seed,panel_indices=panel.tolist(),validation_count=256,truth=gt,grids=results,
    update_costs=updates,quake_lists=int(idx.nlist()),source_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()))
   print('Quake fair seed',seed,'done',flush=True)
if __name__=='__main__':main()
