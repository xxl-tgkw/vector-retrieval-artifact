"""Recompute Table 2 from the two spatial raw-log families (standard library)."""
from pathlib import Path
import gzip
import json
import statistics

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'


def read(folder,name):
    with gzip.open(RESULTS/folder/name,'rt') as f:
        return json.load(f)


def totals(d,path):
    update=prep=index=search=0.
    recall=[]
    for e in d['events'][1:]:
        v=e['views']['radius3']
        index+=e['native_update_ms']
        if path=='zone_bitmap':
            update+=e['selector_update_ms']
            queries=v['test']
        else:
            update+=e['path_updates_ms'][path]
            queries=v['paths'][path]
        assert len(queries)==32
        for q in queries:
            prep+=q['prepare_ms']
            search+=q['search_ms']
            recall.append(q['recall'])
    build=d['selector_build_ms'] if path=='zone_bitmap' else d['path_build_ms'][path]
    return build,update,prep,index+update+prep+search,statistics.mean(recall)


def main():
    for n,ret,count in [(100000,0,3),(100000,1,3),(1000000,0,2)]:
        rows={p:[] for p in ('active_scan','zone_postings','rtree','zone_bitmap')}
        for seed in range(count):
            name=f'run_{n}_{ret}_{seed}.json.gz'
            a=read('spatial_paths_v2',name)
            b=read('zone_bitmap_v2',name)
            for e,f in zip(a['events'],b['events'],strict=True):
                x=e['views']['radius3']
                y=f['views']['radius3']
                assert x['budget']==y['budget']
                for queries in x['paths'].values():
                    for u,v in zip(queries,y['test'],strict=True):
                        assert all(u[k]==v[k] for k in ('query_index','mask_sha256','ids','recall'))
            for path in rows:
                rows[path].append(totals(b if path=='zone_bitmap' else a,path))
        print(n, 'expiry' if ret else 'append', 'build update predicate C recall')
        for key,values in rows.items():
            rows[key]=[statistics.mean(xs) for xs in zip(*values)]
            print(key, ' '.join(f'{v:.1f}' for v in rows[key][:4]),f'{rows[key][-1]:.4f}')
        ratio=rows['active_scan'][3]/rows['zone_bitmap'][3]
        print(f'ratio of mean C, scan / zone bitmap = {ratio:.3f} ({ratio:.1f}x)')


if __name__=='__main__':
    main()
