"""Dynamic native R*-tree, live zone postings and active scan under one circle/ANN task."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np,faiss
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'.deps'))
from rtree import index as rtindex
from run_operational import fixture,load,dump,Index,now,elapsed,sha

def main():
 out=ROOT/'results/spatial_paths_v2';out.mkdir(exist_ok=True);faiss.omp_set_num_threads(1)
 (out/'environment.json').write_text(json.dumps(dict(implementation='rtree 1.4.1/libspatialindex native R*-tree',threads=1,
  paths=['active_scan','zone_postings','rtree'],predicate='exact Euclidean circle after R-tree bounding box',
  selector='native Faiss IDSelectorBitmap for every path',floor=.99,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
 for scale,retention,seeds in [(100000,False,3),(100000,True,3),(1000000,False,2)]:
  d=fixture(scale);xy=d['pickup_xy_km'];x=d['vectors']
  with np.load(ROOT/'data/tlc2025.npz') as z:zones=z['pickup_zone'][::1000000//scale].copy()
  with np.load(ROOT/'data/zone-catalog.npz') as z:catalog=z['xy_km']
  zids=np.flatnonzero(np.isfinite(catalog).all(1));zxy=catalog[zids]
  for seed in range(seeds):
   dest=out/f'run_{scale}_{int(retention)}_{seed}.json.gz'
   if dest.exists():continue
   w=load(ROOT/('results/retention_tlc' if retention else f'results/tlc_{scale}')/f'workload_{seed}_observed.json.gz')
   first=np.array(w['events'][0]['active_ids'],dtype=np.int64);st=now();obj=Index(x,first,'ivf_fixed',seed);ibuild=elapsed(st)
   st=now();tree=rtindex.Index((int(i),(float(xy[i,0]),float(xy[i,1]),float(xy[i,0]),float(xy[i,1])),None) for i in first);rbuild=elapsed(st)
   st=now();posts={int(z):set() for z in zids}
   for i in first:posts[int(zones[i])].add(int(i))
   pbuild=elapsed(st);rng=np.random.default_rng(seed+831);records=[]
   for e in w['events']:
    active=np.array(e['active_ids'],dtype=np.int64);new=np.array(e['new_ids'],dtype=np.int64);expired=np.array(e['expired_ids'],dtype=np.int64)
    updates={'active_scan':0.,'zone_postings':0.,'rtree':0.};native_update=0.
    if e['round']:
     st=now()
     for i in expired:
      px,py=map(float,xy[i]);tree.delete(int(i),(px,py,px,py))
     for i in new:
      px,py=map(float,xy[i]);tree.insert(int(i),(px,py,px,py))
     updates['rtree']=elapsed(st);st=now()
     for i in expired:posts[int(zones[i])].remove(int(i))
     for i in new:posts[int(zones[i])].add(int(i))
     updates['zone_postings']=elapsed(st);st=now()
     if len(expired):obj.idx.remove_ids(expired)
     obj.idx.add_with_ids(x[new],new);native_update=elapsed(st)
    assert obj.idx.ntotal==len(active) and tree.get_size()==len(active)
    views={}
    for view in ['radius3','radius10'] if scale==100000 else ['radius3']:
     radius=float(view[6:]);panel=e['query_indices'];paths={p:[] for p in updates}
     # One shared budget, chosen only on the same eligible validation IDs.
     val=[]
     for qi,gt in zip(panel[:32],e['truth'][view][:32]):
      loc=d['query_pickup_xy_km'][qi];allowed=active[np.sum((xy[active].astype(np.float64)-loc.astype(np.float64))**2,axis=1)<=radius**2]
      mask=np.zeros((scale+7)//8,dtype=np.uint8);np.bitwise_or.at(mask,allowed//8,(1<<(allowed%8)).astype(np.uint8))
      sel=faiss.IDSelectorBitmap(scale,faiss.swig_ptr(mask));grid={}
      for b in [1,4,16,64,128]:
       param=faiss.SearchParametersIVF();param.nprobe=b;param.sel=sel;st=now();_ds,ids=obj.idx.search(d['queries'][qi][None],10,params=param);ms=elapsed(st)
       grid[str(b)]=dict(ids=ids[0].tolist(),ms=ms,recall=len(set(ids[0])&set(gt))/10)
      val.append(grid)
     ok=[b for b in [1,4,16,64,128] if np.mean([v[str(b)]['recall'] for v in val])+1e-12>=.99];budget=ok[0] if ok else 128
     for qi,gt in zip(panel[32:],e['truth'][view][32:]):
      loc=d['query_pickup_xy_km'][qi].astype(np.float64);expected=None
      for path in rng.permutation(list(paths)):
       st=now()
       if path=='active_scan':candidate=active
       elif path=='zone_postings':
        zz=zids[np.sum((zxy.astype(np.float64)-loc)**2,axis=1)<=radius**2]
        candidate=np.fromiter((i for z in zz for i in posts[int(z)]),dtype=np.int64)
       else:candidate=np.fromiter(tree.intersection((loc[0]-radius,loc[1]-radius,loc[0]+radius,loc[1]+radius)),dtype=np.int64)
       nbox=len(candidate);allowed=candidate[np.sum((xy[candidate].astype(np.float64)-loc)**2,axis=1)<=radius**2]
       # Native bitmap removes ordering/hash-size differences between selectors.
       mask=np.zeros((scale+7)//8,dtype=np.uint8);np.bitwise_or.at(mask,allowed//8,(1<<(allowed%8)).astype(np.uint8))
       sel=faiss.IDSelectorBitmap(scale,faiss.swig_ptr(mask));param=faiss.SearchParametersIVF();param.nprobe=budget;param.sel=sel;prep=elapsed(st)
       if expected is None:expected=mask.copy()
       else:assert np.array_equal(mask,expected)
       faiss.cvar.indexIVF_stats.reset();st=now();_ds,ids=obj.idx.search(d['queries'][qi][None],10,params=param);ms=elapsed(st)
       paths[path].append(dict(query_index=int(qi),candidate_count=nbox,eligible=len(allowed),mask_sha256=sha(mask),prepare_ms=prep,search_ms=ms,
        ndis=int(faiss.cvar.indexIVF_stats.ndis),ids=ids[0].tolist(),recall=len(set(ids[0])&set(gt))/10))
     views[view]=dict(budget=budget,feasible=bool(ok),validation=val,paths=paths)
    records.append(dict(round=e['round'],active=len(active),native_update_ms=native_update,path_updates_ms=updates,views=views))
   tree.close();dump(dest,dict(scale=scale,retention=retention,seed=seed,index_build_ms=ibuild,
    path_build_ms=dict(active_scan=0.,rtree=rbuild,zone_postings=pbuild),events=records,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
   print('spatial paths',scale,retention,seed,'done',flush=True)
if __name__=='__main__':
 with threadpool_limits(1):main()
