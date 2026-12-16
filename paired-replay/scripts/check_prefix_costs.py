"""Rebuild all 48 primary prefix comparisons directly from per-batch results."""
import csv
import gzip
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FRESH=ROOT/'results/fresh_v4'


def read(name):
    with gzip.open(FRESH/(name+'.json.gz'),'rt') as f:
        return json.load(f)['events']


def policy(name,w):
    rows={n:dict(u=0,q=0,v=0,ok=True) for n in range(128,1025,128)}
    run=read(name)
    assert len(run)==len(w)==5
    for e,state in zip(run,w,strict=True):
        gt=state['truth']
        v=0.
        passed=False
        for j,(b,x) in enumerate(e['validation'].items()):
            assert int(b)==2**j and not passed
            hits=sum(len(set(y)&set(g)) for y,g in zip(x['ids'],gt[:256],strict=True))
            assert hits==x['hits']
            v+=sum(x['ms'])
            passed=hits*1000>=2560*999
        assert passed or int(b)==128
        budget=min(128,2*int(b))
        assert e['chosen']['margin']==budget
        test=e['test'][str(budget)]
        scores=[len(set(y)&set(g)) for y,g in zip(test['ids'],gt[256:],strict=True)]
        assert len(scores)==1024 and len(test['ms'])==8
        for n,r in rows.items():
            r['ok'] &= passed and sum(scores[:n])*1000>=n*10*999
            r['v']+=v
            r['u']+=e['insert_ms']+e['maintenance_ms']
            r['q']+=sum(test['ms'][:n//128])
    return rows


def main():
    with (ROOT/'exploratory/scale_readers/pairs.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['origin']=='v4']
    ledger={(r['city'],int(r['seed']),int(r['requests_per_update'])):r for r in rows}
    assert len(ledger)==len(rows)==48
    for city in ('divvy','tlc'):
        for seed in range(3):
            tag=f'{city}_{seed}_observed'
            w=read('workload_'+tag)
            f,r=[policy('run_'+tag+'_ivf_'+p,w) for p in ('fixed','rebuilt')]
            first=[None,None]
            for n,a in f.items():
                b=r[n]
                u=b['u']-a['u']
                s=a['q']-b['q']
                v=b['v']-a['v']
                row=ledger[city,seed,n]
                assert row['both']==str(a['ok'] and b['ok'])
                for key,x in zip(('added_update_ms','saved_search_ms','delta_C_ms','delta_CV_ms'),(u,s,u-s,u-s+v)):
                    assert math.isclose(float(row[key]),x,abs_tol=1e-7),key
                for k,delta in enumerate((u-s,u-s+v)):
                    if first[k] is None and a['ok'] and b['ok'] and delta<0:
                        first[k]=n
            print(city,seed,'first C / C+V',first,'delta V',round(v,3),'ms')
    print('Verified 48 paired prefixes including 96 cost differences and all quality gates.')


if __name__=='__main__':
    main()
