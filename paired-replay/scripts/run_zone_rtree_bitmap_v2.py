"""Native R-tree on public zone centers + maintained per-zone active-ID bitmaps.
No future trip visibility: geometry is a public catalog, and bitmap bits change
only on base ingestion, insertion, and expiration. Charge every bitmap update.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np,faiss
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'.deps'))
from rtree import index as ri
from run_operational import fixture,load,dump,Index,now,elapsed,sha

def main():
 faiss.omp_set_num_threads(1);out=ROOT/'results/zone_bitmap_v2';out.mkdir(exist_ok=True)
 for scale,retention,seeds in [(100000,False,3),(100000,True,3),(1000000,False,2)]:
  d=fixture(scale);xy=d['pickup_xy_km']
  with np.load(ROOT/'data/tlc2025.npz') as z:zones=z['pickup_zone'][::1000000//scale].copy()
  with np.load(ROOT/'data/zone-catalog.npz') as z:catalog=z['xy_km'].astype(np.float64)
  zids=np.flatnonzero(np.isfinite(catalog).all(1));nbytes=(scale+7)//8
  def update(bitmaps,ids,insert):
   for zone in np.unique(zones[ids]):
    rows=ids[zones[ids]==zone];mask=(1<<(rows%8)).astype(np.uint8)
    if insert:np.bitwise_or.at(bitmaps[zone],rows//8,mask)
    else:np.bitwise_and.at(bitmaps[zone],rows//8,~mask)
  for seed in range(seeds):
   dest=out/f'run_{scale}_{int(retention)}_{seed}.json.gz'
   if dest.exists():continue
   w=load(ROOT/('results/retention_tlc' if retention else f'results/tlc_{scale}')/f'workload_{seed}_observed.json.gz');base=np.array(w['events'][0]['active_ids'],dtype=np.int64)
   st=now();obj=Index(d['vectors'],base,'ivf_fixed',seed);ibuild=elapsed(st)
   st=now();tree=ri.Index((int(i),(*catalog[i],*catalog[i]),None) for i in zids);bits=np.zeros((len(catalog),nbytes),dtype=np.uint8);update(bits,base,True);build=elapsed(st);events=[]
   for e in w['events']:
    new=np.array(e['new_ids'],dtype=np.int64);expired=np.array(e['expired_ids'],dtype=np.int64);active=np.array(e['active_ids'],dtype=np.int64);maint=ins=0.
    if e['round']:
     st=now();update(bits,expired,False);update(bits,new,True);maint=elapsed(st);st=now()
     if len(expired):obj.idx.remove_ids(expired)
     obj.idx.add_with_ids(d['vectors'][new],new);ins=elapsed(st)
    views={}
    for view in ['radius3','radius10'] if scale==100000 else ['radius3']:
     radius=float(view[6:]);calls=[];val=[]
     for j,qi in enumerate(e['query_indices']):
      loc=d['query_pickup_xy_km'][qi].astype(np.float64);gt=e['truth'][view][j];st=now()
      zz=np.fromiter(tree.intersection((loc[0]-radius,loc[1]-radius,loc[0]+radius,loc[1]+radius)),dtype=np.int64)
      zz=zz[np.sum((catalog[zz]-loc)**2,axis=1)<=radius**2];mask=np.bitwise_or.reduce(bits[zz],axis=0) if len(zz) else np.zeros(nbytes,dtype=np.uint8)
      selector=faiss.IDSelectorBitmap(scale,faiss.swig_ptr(mask));prepare=elapsed(st)
      expected=active[np.sum((xy[active].astype(np.float64)-loc)**2,axis=1)<=radius**2]
      check=np.zeros(nbytes,dtype=np.uint8);np.bitwise_or.at(check,expected//8,(1<<(expected%8)).astype(np.uint8));assert np.array_equal(mask,check)
      if j<32:
       grid={}
       for b in [1,4,16,64,128]:
        param=faiss.SearchParametersIVF();param.nprobe=b;param.sel=selector;st=now();_ds,ids=obj.idx.search(d['queries'][qi][None],10,params=param);ms=elapsed(st)
        grid[str(b)]=dict(ids=ids[0].tolist(),ms=ms,recall=len(set(ids[0])&set(gt))/10,prepare_ms=prepare)
       val.append(grid)
       if j==31:
        ok=[b for b in [1,4,16,64,128] if np.mean([v[str(b)]['recall'] for v in val])+1e-12>=.99];budget=ok[0] if ok else 128
      else:
       param=faiss.SearchParametersIVF();param.nprobe=budget;param.sel=selector;st=now();_ds,ids=obj.idx.search(d['queries'][qi][None],10,params=param);ms=elapsed(st)
       calls.append(dict(query_index=int(qi),prepare_ms=prepare,search_ms=ms,mask_sha256=sha(mask),ids=ids[0].tolist(),recall=len(set(ids[0])&set(gt))/10))
     views[view]=dict(budget=budget,validation=val,test=calls)
    events.append(dict(round=e['round'],active=len(active),native_update_ms=ins,selector_update_ms=maint,views=views))
   tree.close();dump(dest,dict(scale=scale,retention=retention,seed=seed,selector_build_ms=build,index_build_ms=ibuild,bitmap_bytes=int(bits.nbytes),events=events,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
   print('zone Rtree bitmap',scale,retention,seed,'done',flush=True)
if __name__=='__main__':
 with threadpool_limits(1):main()
