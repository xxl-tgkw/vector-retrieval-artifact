"""Official Quake on the operational event replay; global view, native history."""
import argparse,importlib.util,json,sysconfig,os,time,hashlib
from pathlib import Path
import faiss,numpy as np,torch
from threadpoolctl import threadpool_limits
from run_operational import ROOT,fixture,load,dump,now,elapsed

default_source=ROOT/'external/quake' if (ROOT/'external/quake').exists() else ROOT.parent/'ssdbm2027/external/quake'
SOURCE=Path(os.environ.get('QUAKE_SOURCE_DIR',str(default_source)))
candidates=[SOURCE/b/('_bindings'+sysconfig.get_config_var('EXT_SUFFIX')) for b in ['build-sstd','build-ssdbm','build-mdm']]
SO=Path(os.environ['QUAKE_BINDINGS_PATH']) if 'QUAKE_BINDINGS_PATH' in os.environ else next(p for p in candidates if p.exists())
spec=importlib.util.spec_from_file_location('_bindings',SO);quake=importlib.util.module_from_spec(spec);spec.loader.exec_module(quake)

def main():
    p=argparse.ArgumentParser();p.add_argument('--scale',type=int,default=100000);p.add_argument('--seeds',type=int,default=3);p.add_argument('--retention',action='store_true');a=p.parse_args()
    input_folder=ROOT/'results'/('retention_tlc' if a.retention else f'tlc_{a.scale}')
    out=ROOT/'results'/('quake_retention' if a.retention else f'quake_tlc_{a.scale}');out.mkdir(exist_ok=True)
    (out/'environment.json').write_text(json.dumps(dict(upstream='https://github.com/marius-team/quake',
        commit='0651c88c5c71343191ef06ee4ed292cb4a01e1aa',threads=1,nlist=128,niter=20,maintenance_window=64,
        build='Release CPU, NUMA off, AVX512 on for the recorded Xeon host; see binding hash',
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),bindings_sha256=hashlib.sha256(SO.read_bytes()).hexdigest(),
        mode='global only; independent native fixed4 / aps95 histories; no query budget scan',
        temporal_semantics='physical removal before insertion and official maintenance after each batch'),indent=2))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);faiss.omp_set_num_threads(1)
    data=fixture(a.scale);x=data['vectors']
    with threadpool_limits(1):
        for seed in range(a.seeds):
            for order in (['observed'] if a.retention else ['observed','shuffled']):
                w=load(input_folder/f'workload_{seed}_{order}.json.gz')
                for mode in ['fixed4','aps95']:
                    dest=out/f'run_{seed}_{order}_{mode}.json.gz'
                    if dest.exists():continue
                    ids=np.asarray(w['events'][0]['active_ids'],dtype='int64')
                    params=quake.IndexBuildParams();params.nlist=128;params.niter=20;params.metric='l2';params.num_workers=0;params.num_merge_workers=1;params.use_gpu=False;params.use_numa=False
                    torch.manual_seed(seed);index=quake.QuakeIndex();st=now();index.build(torch.from_numpy(x[ids].copy()),torch.from_numpy(ids),params)
                    m=quake.MaintenancePolicyParams();m.window_size=64;index.initialize_maintenance_policy(m);build=elapsed(st)
                    sp=quake.SearchParams();sp.k=10;sp.num_threads=1;sp.nprobe=4;sp.recall_target=.95 if mode=='aps95' else -1.
                    events=[]
                    for e in w['events']:
                        ins=dele=maint=0.;action={}
                        if e['round']:
                            expired=np.asarray(e['expired_ids'],dtype='int64');new=np.asarray(e['new_ids'],dtype='int64')
                            if len(expired):
                                st=now();index.remove(torch.from_numpy(expired));dele=elapsed(st)
                            st=now();index.add(torch.from_numpy(x[new].copy()),torch.from_numpy(new));ins=elapsed(st)
                            st=now();v=index.maintenance();maint=elapsed(st);action=dict(splits=int(v.n_splits),merges=int(v.n_deletes))
                        assert index.ntotal()==len(e['active_ids'])
                        qi=np.asarray(e['query_indices']);q=data['queries'][qi];found=[];times=[]
                        for v in q:
                            tv=torch.from_numpy(v[None].copy());st=now();r=index.search(tv,sp);times.append(elapsed(st));found.append(r.ids[0].tolist())
                        recall=[len(set(a)&set(b))/10 for a,b in zip(found,e['truth']['global'])]
                        events.append(dict(round=e['round'],active=len(e['active_ids']),insert_ms=ins,delete_ms=dele,maintenance_ms=maint,
                            actions=action,nlist=int(index.nlist()),ids=found,query_ms=times,recall=recall))
                    dump(dest,dict(scale=a.scale,seed=seed,order=order,retention=a.retention,mode=mode,build_ms=build,events=events))
                    print(a.scale,seed,order,mode,'complete',flush=True)

if __name__=='__main__':main()
