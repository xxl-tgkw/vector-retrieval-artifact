"""Repeated-panel diagnostics. Comparisons are descriptive within a measured schedule."""
from pathlib import Path
import json, gzip, statistics, hashlib

root = Path(__file__).resolve().parents[1]
folder = root/'results/dynamic_amortization_v3'
verified = json.loads((root/'results/dynamic-v3-verification.json').read_text())
assert verified['status']=='passed'
out = []
for path in sorted(folder.glob('run_*.json.gz')):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==verified['files'][path.name]
    with gzip.open(path,'rt') as src:
        r=json.load(src)
    for rule in ['0.95','0.99','0.999']:
        for e in r['events']:
            target=e['targets'][rule]
            batches=target['calls']
            first=[b['ms'] for b in batches if b['repeat']==0]
            rest=[b['ms'] for b in batches if b['repeat']>0]
            n=len(first)*128
            reps=len(batches)//len(first)
            assert (n,reps)==dict(tlc=(512,256),shape=(256,128),stress=(512,64))[r['dataset']]
            assert len(batches)==reps*len(first)
            mean_later=statistics.mean(rest)/128
            mean_first=statistics.mean(first)/128
            out.append(dict(source=r['dataset'],seed=r['seed'],policy=r['policy'],rule=rule,round=e['round'],
                            first_ms=mean_first,later_ms=mean_later,first_over_later=mean_first/mean_later,
                            repeats=reps,queries=n,ndis_per_panel=sum(b['ndis'] for b in batches if b['repeat']==0)))
summary=[]
for src in ['tlc','shape','stress']:
    for rule in ['0.95','0.99','0.999']:
        v=[a for a in out if a['source']==src and a['rule']==rule]
        ratios=[a['first_over_later'] for a in v]
        s=dict(source=src,rule=rule,n=len(v),median=statistics.median(ratios),
               min=min(ratios),max=max(ratios),first_faster=sum(x<1 for x in ratios),
               mean_first_us=1000*statistics.mean(a['first_ms'] for a in v),
               mean_later_us=1000*statistics.mean(a['later_ms'] for a in v))
        summary.append(s)
        print(s)
assert len(out)==504
(root/'results/repeat-diagnostics-v4.json').write_text(json.dumps(dict(status='passed',summary=summary,events=out),indent=2)+'\n')
