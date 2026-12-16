"""Check saved outcomes and reconstruct all decision prefixes offline (stdlib only)."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRESH = ROOT / 'results/fresh_v4'


def read(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)


def check(part,truth,n,spatial,reference=None):
    ids=part['ids']
    assert len(ids)==len(truth)
    hits=[]
    for found,gt in zip(ids,truth,strict=True):
        assert len(found)==len(gt)==10 and len(set(gt))==10 and min(gt)>=0 and max(gt)<n
        returned=[k for k in found if k!=-1]
        assert len(set(returned))==len(returned) and all(0<=k<n for k in returned)
        hits.append(len(set(found)&set(gt)))
    assert sum(hits)==part['hits']
    if reference is not None:
        assert ids==reference['ids'] and part['ndis']==reference['ndis']
    if spatial:
        assert len(part['prep'])==len(part['search'])==len(hits)
        ms=[sum(part['search'][j:j+128])+sum(part['prep'][j:j+128]) for j in range(0,len(ids),128)]
    else:
        ms=part['ms']
    assert len(ms)*128==len(hits) and all(math.isfinite(t) and t>=0 for t in ms)
    return hits,ms


def totals(log,w,spatial,original):
    costs={n:dict(U=0.,P=0.,Q=0.,V=0.,worst=1.,ok=True) for n in range(128,1025,128)}
    assert len(w)==len(log['events'])==5 and log['threads']==1
    for t,(e,g) in enumerate(zip(log['events'],w,strict=True),1):
        n=g['active']
        assert n==500000+t*100000 and len(g['truth'])==1280
        assert (e['maintenance']>0)==(log['policy']=='ivf_rebuilt' and t%2==0)
        assert e['insert']>0 and (e['selector']>0)==spatial
        ref=original['events'][t-1] if original else None
        v=0.
        valid=False
        for j,(b,r) in enumerate(e['validation'].items()):
            assert not valid and int(b)==2**j and j<8
            hits,ms=check(r,g['truth'][:256],n,spatial,ref['validation'][b] if ref else None)
            valid=(1000*sum(hits)>=999*2560)
            v+=sum(ms)
        assert valid or int(b)==128
        assert min(2*int(b),128)==e['margin']
        if ref:
            assert e['margin']==ref['chosen']['margin']
        hits,ms=check(e['test'],g['truth'][256:],n,spatial,ref['test'][str(e['margin'])] if ref else None)
        for size,r in costs.items():
            r['U']+=e['insert']+e['maintenance']+e['selector']
            prep=sum(e['test'].get('prep',[])[:size])
            r['P']+=prep
            r['Q']+=sum(ms[:size//128])-prep
            r['V']+=v
            r['ok'] &= valid and sum(hits[:size])*1000>=999*size*10
            r['worst']=min(r['worst'],sum(hits[:size])/(10*size))
    return costs


def audit(logdir):
    source=hashlib.sha256((HERE/'replay.py').read_bytes()).hexdigest()
    rows=[]
    summary=[]
    times=[]
    tied=0
    for city in ('tlc','divvy'):
        spatial=city=='tlc'
        for seed in range(3):
            if spatial:
                workload=read(logdir/f'tlc_{seed}_truth.json.gz')
                assert workload['source']==source
                panels=read(HERE.parent/'scale_readers/logs'/f'tlc_1000000_{seed}_workload.json.gz')['rounds']
                w=workload['events']
                assert all(e['qi']==p['qi'] for e,p in zip(w,panels,strict=True))
                tied+=sum(e['ties'] for e in w)
            else:
                w=read(FRESH/f'workload_divvy_{seed}_observed.json.gz')['events']
            for rep in range(1 if spatial else 3):
                policies=[]
                for policy in ['ivf_fixed','ivf_rebuilt']:
                    log=read(logdir/f'{city}_{seed}_{rep}_{policy}.json.gz')
                    assert log['source']==source and (log['policy'],log['seed'],log['rep'],log['city'])==(policy,seed,rep,city)
                    times.append((log['start'],log['finish']))
                    old=None if spatial else read(FRESH/f'run_divvy_{seed}_observed_{policy}.json.gz')
                    policies.append(totals(log,w,spatial,old))
                pairs=[]
                for n,f in policies[0].items():
                    b=policies[1][n]
                    delta=sum(b[k]-f[k] for k in 'UPQ')
                    row=dict(city=city,seed=seed,rep=rep,requests=n,both=f['ok'] and b['ok'],delta_C=delta,delta_CV=delta+b['V']-f['V'])
                    for prefix,vals in [('fixed',f),('rebuilt',b)]:
                        row.update({prefix+'_'+k:v for k,v in vals.items()})
                    pairs.append(row)
                rows.extend(pairs)
                brief={k:pairs[-1][k] for k in ['city','seed','rep','both','delta_C','delta_CV','fixed_worst','rebuilt_worst']}
                for metric in ['C','CV']:
                    brief['first_'+metric]=next((a['requests'] for a in pairs if a['both'] and a['delta_'+metric]<0),None)
                summary.append(brief)
    times.sort()
    assert len(times)==24 and all(x[1]<=y[0] for x,y in zip(times,times[1:]))
    return rows,dict(policies=len(times),prefixes=len(rows),spatial_boundary_ties=tied,serial=True,
                     chicago_margin_ids_and_counts_match=True,full=summary)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--logs',default=HERE/'logs',type=Path)
    ap.add_argument('--out',type=Path,help='Write files here. Without this flag compare to the shipped results.')
    opt=ap.parse_args()
    rows,summary=audit(opt.logs)
    import io
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    for filename,txt in [('prefixes.csv',f.getvalue()),('summary.json',json.dumps(summary,indent=2)+'\n')]:
        if opt.out:
            opt.out.mkdir(exist_ok=True,parents=True)
            (opt.out/filename).write_text(txt)
        else:
            assert (HERE/filename).read_text()==txt,filename
    for r in summary['full']:
        print(r['city'],r['seed'],r['rep'],r['both'],round(r['delta_C'],1),round(r['delta_CV'],1),
              r['first_C'],r['first_CV'],r['fixed_worst'],r['rebuilt_worst'])
    print('Verified',len(rows),'prefix pairs')


if __name__=='__main__':
    main()
