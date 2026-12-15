"""Observed event-time replay, exact spatial predicates, and costed native refresh."""
import argparse,gzip,hashlib,json,os,platform,time,sys
from pathlib import Path
import faiss,numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
POLICIES=['flat','ivf_fixed','ivf_warm','ivf_partial','ivf_rebuilt','hnsw']
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def now():return time.perf_counter_ns()
def elapsed(t):return (now()-t)/1e6
def dump(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    with gzip.open(p,'wt',compresslevel=5) as f:json.dump(v,f)
def load(p):
    with gzip.open(p,'rt') as f:return json.load(f)

def fixture(scale):
    with np.load(ROOT/'data/tlc2025.npz') as z:
        ids=np.arange(0,1000000,1000000//scale)
        data={k:z[k][ids].copy() for k in ['vectors','source_ids','pickup_xy_km','completion_s']}
        data.update({k:z[k].copy() for k in ['queries','query_source_ids','query_pickup_xy_km','query_completion_s']})
    return data

def exact(x,active,q,xy,qxy,radius):
    truths=[];thresholds=[];eligible=[]
    for v,p in zip(q,qxy):
        ids=active
        if radius is not None:ids=ids[np.sum((xy[ids].astype('float64')-p.astype('float64'))**2,axis=1)<=radius**2]
        assert len(ids)>=10,len(ids)
        dd=cdist(v[None].astype('float64'),x[ids].astype('float64'),'sqeuclidean')[0]
        top=np.argpartition(dd,9)[:10];top=top[np.argsort(dd[top],kind='stable')]
        truths.append(ids[top[:10]].tolist());thresholds.append(dd[top[9:11]].tolist());eligible.append(len(ids))
    return truths,thresholds,eligible

def workload(scale,seed,order,retention):
    d=fixture(scale);n=len(d['vectors']);base=n//2;rounds=10 if retention else 5;batch=(n-base)//rounds
    arrival=np.arange(n)
    if order=='shuffled':np.random.default_rng(20261214+seed).shuffle(arrival[base:])
    events=[];previous=np.array([],dtype='int64')
    radii=[None,3.,10.] if scale==100000 else [None,3.]
    for t in range(rounds+1):
        cutoff=base+t*batch;active=arrival[:cutoff]
        watermark=int(d['completion_s'][cutoff-1])
        if retention:active=active[d['completion_s'][active]>watermark-7*86400]
        new=np.setdiff1d(active,previous,assume_unique=True) if t else np.array([],dtype='int64')
        expired=np.setdiff1d(previous,active,assume_unique=True)
        # Observed query records must be available at the replay's event-time watermark.
        qpool=np.flatnonzero(d['query_completion_s']<=watermark)
        rng=np.random.default_rng(seed+10000+t);qi=rng.choice(qpool,64,replace=False)
        q=d['queries'][qi];qxy=d['query_pickup_xy_km'][qi]
        # Rare low-density zones can lack k spatial matches; freeze eligible requests before any ANN result.
        ok=np.ones(len(qi),dtype=bool)
        for j,p in enumerate(qxy):
            count=np.sum(np.sum((d['pickup_xy_km'][active]-p)**2,axis=1)<=9)
            ok[j]=count>=10
        if not ok.all():
            candidates=rng.permutation(qpool)
            valid=[]
            for candidate in candidates:
                p=d['query_pickup_xy_km'][candidate]
                if np.sum(np.sum((d['pickup_xy_km'][active]-p)**2,axis=1)<=9)>=10:valid.append(int(candidate))
                if len(valid)==64:break
            qi=np.asarray(valid);assert len(qi)==64;q=d['queries'][qi];qxy=d['query_pickup_xy_km'][qi]
        truth={};sizes={};boundary={}
        for radius in radii:
            key='global' if radius is None else f'radius{int(radius)}'
            a,b,c=exact(d['vectors'],active,q,d['pickup_xy_km'],qxy,radius)
            truth[key]=a;boundary[key]=b;sizes[key]=c
        events.append(dict(round=t,active_ids=active.tolist(),new_ids=new.tolist(),expired_ids=expired.tolist(),
            watermark_s=watermark,query_indices=qi.tolist(),truth=truth,eligible_counts=sizes,boundary_distances=boundary))
        previous=active
    return dict(scale=scale,seed=seed,order=order,retention=retention,base=base,batch=batch,
        x_sha256=sha(d['vectors']),events=events,
        contract='common base and common query panel per checkpoint; shuffled suffix changes membership, not source timestamps',
        query_rule='source holdout, completed by observed watermark, minimum ten radius-3 eligible corpus records')

class Index:
    def __init__(self,x,ids,policy,seed):
        self.policy=policy;self.seed=seed;self.x=x;self.build(ids)
    def build(self,ids,centers=None):
        x=self.x[ids];dim=x.shape[1]
        if self.policy=='flat':idx=faiss.IndexIDMap2(faiss.IndexFlatL2(dim))
        elif self.policy=='hnsw':
            raw=faiss.IndexHNSWFlat(dim,16);raw.hnsw.efConstruction=100;raw.hnsw.rng=faiss.RandomGenerator(self.seed);idx=faiss.IndexIDMap2(raw)
        else:
            idx=faiss.IndexIVFFlat(faiss.IndexFlatL2(dim),dim,128)
            if centers is None:
                idx.cp.seed=self.seed;idx.cp.niter=20;idx.cp.max_points_per_centroid=256;idx.train(x)
            else:idx.quantizer.add(centers);idx.is_trained=True
        idx.add_with_ids(x,np.asarray(ids,dtype='int64'));self.idx=idx
    def refine_centers(self,sample,centers):
        for _ in range(5):
            quant=faiss.IndexFlatL2(sample.shape[1]);quant.add(centers);_,lab=quant.search(sample,1)
            for j in range(len(centers)):
                members=sample[lab[:,0]==j]
                if len(members):centers[j]=members.mean(0)
        return centers
    def refresh(self,ids):
        detail={}
        if self.policy=='ivf_warm':
            centers=self.idx.quantizer.reconstruct_n(0,128)
            selected=np.random.default_rng(self.seed+len(ids)).choice(ids,min(8192,len(ids)),replace=False)
            centers=self.refine_centers(self.x[selected],centers);self.build(ids,centers)
            detail=dict(reassigned=len(ids),refined_lists=128)
        elif self.policy=='ivf_partial':
            # Diagnostic baseline: refine the 16 most occupied lists, retaining all other list centroids.
            sizes=np.array([self.idx.invlists.list_size(j) for j in range(128)])
            chosen=np.argsort(sizes,kind='stable')[-16:];parts=[]
            for j in chosen:
                count=int(sizes[j])
                if count:
                    pointer=self.idx.invlists.get_ids(int(j))
                    parts.append(faiss.rev_swig_ptr(pointer,count).copy())
                    self.idx.invlists.release_ids(int(j),pointer)
            rows=np.concatenate(parts);centers=self.idx.quantizer.reconstruct_n(0,128)
            sample=self.x[np.random.default_rng(self.seed+len(ids)).choice(rows,min(8192,len(rows)),replace=False)]
            centers[chosen]=self.refine_centers(sample,centers[chosen].copy())
            removed=self.idx.remove_ids(np.ascontiguousarray(rows,dtype='int64'));assert removed==len(rows)
            self.idx.quantizer.reset();self.idx.quantizer.add(centers)
            self.idx.add_with_ids(self.x[rows],np.ascontiguousarray(rows,dtype='int64'))
            detail=dict(reassigned=len(rows),refined_lists=16)
        else:self.build(ids);detail=dict(reassigned=len(ids),refined_lists=128)
        return detail
    def query(self,q,truth,budget,xy,qxy,radius):
        if self.policy.startswith('ivf'):self.idx.nprobe=budget
        if self.policy=='hnsw':faiss.downcast_index(self.idx.index).hnsw.efSearch=budget
        found=[];times=[];select_ms=[];ndis=[];eligible_sizes=[]
        for v,loc in zip(q,qxy):
            st=now();params=None;allowed=None
            if radius is not None:
                allowed=np.flatnonzero(np.sum((xy-loc)**2,axis=1)<=radius**2).astype('int64')
                if self.policy.startswith('ivf'):
                    selector=faiss.IDSelectorBatch(allowed)
                    params=faiss.SearchParametersIVF();params.nprobe=budget;params.sel=selector
            select_ms.append(elapsed(st))
            stats=faiss.cvar.indexIVF_stats if self.policy.startswith('ivf') else None
            if stats is not None:stats.reset()
            st=now()
            if radius is not None and self.policy=='flat':
                # Exact post-mask path scans only currently active eligible stable IDs.
                present=faiss.vector_to_array(self.idx.id_map);candidate=np.intersect1d(present,allowed)
                dd=np.sum((self.x[candidate]-v)**2,axis=1);ii=np.argpartition(dd,9)[:10]
                ii=ii[np.argsort(dd[ii],kind='stable')];got=candidate[ii]
            elif params is not None:_,got=self.idx.search(v[None],10,params=params);got=got[0]
            else:_,got=self.idx.search(v[None],10);got=got[0]
            times.append(elapsed(st));found.append(got.tolist());ndis.append(int(stats.ndis) if stats else None)
            eligible_sizes.append(len(allowed) if allowed is not None else None)
        return dict(ids=found,query_ms=times,predicate_ms=select_ms,ndis=ndis,
            recall=[len(set(a)&set(b))/10 for a,b in zip(found,truth)],predicate_candidate_counts=eligible_sizes)

def evaluate(w,policy):
    d=fixture(w['scale']);x=d['vectors'];st=now();obj=Index(x,np.array(w['events'][0]['active_ids'],dtype='int64'),policy,w['seed']);build=elapsed(st)
    grid=[0] if policy=='flat' else [16,64,256] if policy=='hnsw' else [1,4,16,64,128]
    records=[]
    for e in w['events']:
        ids=np.asarray(e['active_ids'],dtype='int64');new=np.asarray(e['new_ids'],dtype='int64');expired=np.asarray(e['expired_ids'],dtype='int64')
        ins=dele=maint=0.;detail={}
        if e['round']:
            if policy=='hnsw' and len(expired):
                st=now();obj.build(ids);maint=elapsed(st);detail=dict(reconstruction=True)
            else:
                if len(expired):
                    st=now();n=obj.idx.remove_ids(expired);dele=elapsed(st);assert n==len(expired)
                st=now();obj.idx.add_with_ids(x[new],new);ins=elapsed(st)
                if e['round']%2==0 and policy in ['ivf_warm','ivf_partial','ivf_rebuilt']:
                    st=now();detail=obj.refresh(ids);maint=elapsed(st)
        assert obj.idx.ntotal==len(ids)
        qi=np.asarray(e['query_indices']);q=d['queries'][qi];qxy=d['query_pickup_xy_km'][qi]
        views={}
        for view,gt in e['truth'].items():
            if policy=='hnsw' and view!='global':continue
            radius=None if view=='global' else float(view[6:])
            budgets={}
            for b in np.random.default_rng(w['seed']+e['round']+600).permutation(grid):
                value=obj.query(q,gt,int(b),d['pickup_xy_km'],qxy,radius)
                budgets[str(b)]={role:{k:v[a:z] for k,v in value.items()} for role,a,z in [('validation',0,32),('test',32,64)]}
            views[view]=budgets
        diagnostics={}
        if policy.startswith('ivf'):
            sizes=np.asarray([obj.idx.invlists.list_size(j) for j in range(128)],dtype=float)
            diagnostics=dict(imbalance=float(128*np.sum(sizes**2)/len(ids)**2),max_list_size=float(max(sizes)))
        records.append(dict(round=e['round'],active=len(ids),insert_ms=ins,delete_ms=dele,maintenance_ms=maint,
            refresh_detail=detail,serialized_bytes=len(faiss.serialize_index(obj.idx)),views=views,diagnostics=diagnostics))
    return dict(scale=w['scale'],seed=w['seed'],order=w['order'],retention=w['retention'],policy=policy,
        build_ms=build,events=records,threads=1,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

def main():
    p=argparse.ArgumentParser();p.add_argument('--scale',type=int,choices=[100000,1000000],default=100000)
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--retention',action='store_true')
    p.add_argument('--policies',nargs='+',default=POLICIES);args=p.parse_args()
    folder=ROOT/'results'/('retention_tlc' if args.retention else f'tlc_{args.scale}');folder.mkdir(exist_ok=True)
    faiss.omp_set_num_threads(1)
    env=dict(faiss=faiss.__version__,numpy=np.__version__,threads=1,scale=args.scale,
        dataset='tlc2025',retention=args.retention,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        predicate='radius on pickup-zone centroid, kilometers, selector IDs + active index state; predicate preparation cost retained',
        query_rules='event-time available held-out records; 32 validation + 32 test per checkpoint')
    (folder/'environment.json').write_text(json.dumps(env,indent=2))
    with threadpool_limits(1):
        for seed in range(args.seeds):
            for order in (['observed'] if args.retention else ['observed','shuffled']):
                path=folder/f'workload_{seed}_{order}.json.gz'
                if path.exists():w=load(path)
                else:w=workload(args.scale,seed,order,args.retention);dump(path,w)
                for policy in np.random.default_rng(seed+1200).permutation(args.policies):
                    dest=folder/f'run_{seed}_{order}_{policy}.json.gz'
                    if dest.exists():continue
                    r=evaluate(w,policy);dump(dest,r);print(args.scale,seed,order,policy,'complete',flush=True)

if __name__=='__main__':main()
