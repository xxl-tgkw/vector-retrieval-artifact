"""Audit all recorded retrievals and emit per-seed ledgers, paired costs and a TeX table."""
import csv, hashlib, json, statistics
import numpy as np
from run_operational import ROOT,load
from run_fresh_v4 import OUT

POLS=['ivf_fixed','ivf_partial','ivf_warm','ivf_rebuilt']
CITIES=['tlc','divvy']
RULES=['0.99','0.999','margin']
ORDERS=['observed','shuffled']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate(g,gt,active):
    ids=np.array(g['ids'])
    assert ids.shape==(len(gt),10)
    assert len(g['ms'])==len(g['ndis'])==len(gt)//128
    assert all(0<t<1e6 for t in g['ms']) and min(g['ndis'])>=0
    assert (ids>=-1).all() and (ids<len(active)).all()
    assert active[ids[ids>=0]].all()
    ordered=np.sort(ids,axis=1)
    assert not np.any((np.diff(ordered,axis=1)==0)&(ordered[:,1:]>=0))
    hits=int((ids[:,:,None]==gt[:,None,:]).any(axis=2).sum())
    assert hits==g['hits']
    return len(gt)

def audit(city,seed,order,policy,work,files):
    tag=f'{city}_{seed}_{order}'
    dest=OUT/f'run_{tag}_{policy}.json.gz'
    r=load(dest)
    assert (r['city'],r['seed'],r['order'],r['policy'])==(city,seed,order,policy)
    assert r['source_sha256']==digest(ROOT/'scripts/run_fresh_v4.py')
    assert len(r['events'])==5 and r['build_ms']>0
    files[dest.name]=digest(dest)
    n=100000 if city=='tlc' else 1000000
    ids=np.arange(n)
    if order=='shuffled':
        np.random.default_rng(46000+seed).shuffle(ids[n//2:])
    checks=0
    ledgers={rule:[] for rule in RULES}
    for t,(e,s) in enumerate(zip(r['events'],work['events'],strict=True),1):
        assert e['round']==s['round']==t
        assert e['insert_ms']>0
        if policy=='ivf_fixed' or t%2:assert e['maintenance_ms']==0 and not e['refresh']
        else:
            assert e['maintenance_ms']>0
            assert e['refresh']['refined_lists']==(16 if policy=='ivf_partial' else 128)
            assert 0<e['refresh']['reassigned']<=s['active']
            if policy!='ivf_partial':assert e['refresh']['reassigned']==s['active']
        mask=np.zeros(n,dtype=bool)
        mask[ids[:s['active']]]=True
        gt=np.asarray(s['truth'])
        v=e['validation']
        for key,g in v.items():checks+=validate(g,gt[:256],mask)
        for key,g in e['test'].items():checks+=validate(g,gt[256:],mask)
        for rule in RULES:
            floor='0.999' if rule=='margin' else rule
            passing=[int(k) for k,g in v.items() if g['hits']*1000>=int(1000*float(floor))*2560]
            choice=min(passing,default=128)
            if floor=='0.999':assert list(map(int,v))==[2**j for j in range(8) if 2**j<=choice]
            b=min(128,2*choice) if rule=='margin' else choice
            assert e['chosen'][rule]==b and e['feasible'][floor]==bool(passing)
            test=e['test'][str(b)]
            val=sum(sum(g['ms']) for k,g in v.items() if int(k)<=choice)
            query=sum(test['ms'])
            op=e['insert_ms']+e['maintenance_ms']
            ledgers[rule].append(dict(checkpoint=t,b=b,feasible=bool(passing),recall=test['hits']/10240,
                              four=e['test']['4']['hits']/10240,ndis=sum(test['ndis']),query=query,
                              I=e['insert_ms'],M=e['maintenance_ms'],C=op+query,V=val,CV=op+query+val))
        assert set(map(int,e['test']))==set(e['chosen'].values())|{4}
    summaries=[]
    for rule,rows in ledgers.items():
        cost={k:sum(e[k] for e in rows) for k in ('I','M','query','C','V','CV','ndis')}
        assert abs(cost['CV']-cost['I']-cost['M']-cost['query']-cost['V'])<1e-8
        worst=min(e['recall'] for e in rows)
        feasible=all(e['feasible'] for e in rows)
        summaries.append(dict(city=city,order=order,policy=policy,seed=seed,rule=rule,build=r['build_ms'],**cost,
                              R=statistics.mean(e['recall'] for e in rows),W=worst,feasible=feasible,
                              four=statistics.mean(e['four'] for e in rows),valid=feasible and worst>=(.99 if rule=='0.99' else .999),
                              events=rows))
    return summaries,checks

def aggregate(records):
    def group(city,order,policy,rule):
        rows=sorted([r for r in records if (r['city'],r['order'],r['policy'],r['rule'])==(city,order,policy,rule)],key=lambda r:r['seed'])
        assert [r['seed'] for r in rows]==[0,1,2]
        return rows
    out=[]
    for city in CITIES:
        for order in ORDERS:
            for rule in RULES:
                ref=group(city,order,'ivf_fixed',rule)
                for pol in POLS:
                    rows=group(city,order,pol,rule)
                    paired=[dict(seed=r['seed'],both=r['valid'] and f['valid'],C_ratio=r['C']/f['C'],CV_ratio=r['CV']/f['CV'],ndis_ratio=r['ndis']/f['ndis']) for r,f in zip(rows,ref)]
                    values={k:statistics.mean(r[k] for r in rows) for k in ['C','CV','V','M','I','R','W','four','ndis']}
                    diffs=[a['four']-b['four'] for a,b in zip(group(city,'observed',pol,rule),group(city,'shuffled',pol,rule))]
                    out.append(dict(city=city,order=order,policy=pol,rule=rule,**values,passed=sum(r['valid'] for r in rows),feasible=sum(r['feasible'] for r in rows),
                                    order_delta_4=diffs,paired=paired,eligible=sum(r['both'] for r in paired),
                                    wins=sum(r['both'] and r['C_ratio']<1 for r in paired),
                                    wins_cv=sum(r['both'] and r['CV_ratio']<1 for r in paired)))
    return out

def render(summary):
    lines=[r'\begin{table}[t]',r'\centering\small',r'\caption{One-pass requests in completion order. Plain and Margin give seeds passing 0.999 at every update (of three) and mean $C$ (s) over all seeds. Wins count lower $C$ than fixed IVF among qualifying pairs with the margin.}',r'\label{tab:fresh}',r'\begin{tabular}{llrrr}',r'\toprule',r'Corpus & IVF & Plain & Margin & Wins \\',r'\midrule']
    for city,name in zip(CITIES,['NYC 100k','Chicago 1M']):
        for i,pol in enumerate(POLS):
            plain,margin=[next(r for r in summary if (r['city'],r['order'],r['policy'],r['rule'])==(city,'observed',pol,rule)) for rule in RULES[1:]]
            wins='--' if not i else f"{margin['wins']}/{margin['eligible']}"
            lines.append(f"{name if i==0 else ''} & {pol[4:].title()} & {plain['passed']} / {plain['C']/1000:.2f} & {margin['passed']} / {margin['C']/1000:.2f} & {wins}"+r' \\')
        if city=='tlc':lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (ROOT/'assets/fresh_v4_table.tex').write_text('\n'.join(lines)+'\n')

def main():
    records=[]; checks=0; files={}
    for city in CITIES:
        cert=json.loads((ROOT/f'results/oracle-{city}-v4.json').read_text())
        assert cert['status']=='passed' and cert['queries']==38400 and cert['active_states']==30
        for seed in range(3):
            for order in ORDERS:
                p=OUT/f'workload_{city}_{seed}_{order}.json.gz'
                files[p.name]=digest(p)
                assert files[p.name]==cert['source_hashes'][p.name]
                w=load(p)
                for pol in POLS:
                    rows,count=audit(city,seed,order,pol,w,files)
                    records.extend(rows)
                    checks+=count
                print(city,seed,order,checks,flush=True)
    assert len(records)==144 and len(files)==60
    summary=aggregate(records)
    def save(name,d): (ROOT/f'results/{name}.json').write_text(json.dumps(d,indent=2)+'\n')
    save('fresh-v4-ledgers',records)
    save('fresh-v4-summary',summary)
    with (ROOT/'results/fresh-v4-summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=[k for k in summary[0] if k not in ['paired','order_delta_4']],extrasaction='ignore')
        writer.writeheader();writer.writerows(summary)
    render(summary)
    save('fresh-v4-verification',dict(status='passed',run_count=len(records)//3,returned_query_checks=checks,checked_oracle_queries=76800,active_states=60,alternative_ledgers=len(records),files=files))
if __name__=='__main__':main()
