"""Verify and regenerate exact sentence and grouped tests from unlabeled histograms.
Usage: python replay_aggregates.py [--build PATH_TO_EXTRACTED_ORIGINAL]
No test text, row indices, prediction strings or per-label annotations in histograms.
"""
import argparse,csv,gzip,json,sys
from collections import Counter
from pathlib import Path
from fractions import Fraction
from exact_swaps import exact,holm,inputs,read,checks,distribution
HERE=Path(__file__).resolve().parent
def build(root,dest):
    from group_swaps import canonical,group
    meta=list(csv.DictReader((HERE.parent/'03_Statistics/english_clusters.csv').open()))
    allrows=[]
    for ds in ('rest-16','GERestaurant'):
        test=read(root/'04_Datasets/normalized_jsonl'/f'{ds}_test.jsonl')
        ks=[r['review_group'] for r in meta] if ds=='rest-16' else [canonical(r['text']) for r in test]
        for task in ('acsa','acd'):
            raw={}
            for d in ('hybrid_v3','consensus_v3_1','consensus_ablation_v3_1'):
                for path in sorted((root/'05_Experiments'/d/(ds+'_'+task)).glob('predictions_2026_*.jsonl')):
                    rs=read(path)
                    assert [r['id'] for r in rs]==[r['id'] for r in test]
                    raw[path.stem[17:]]=rs
            for metric in ('multiset','set'):
                val={n:inputs(rs,metric) for n,rs in raw.items()}
                for level in ('sentence','group'):
                    cs=val if level=='sentence' else {n:group(data,ks) for n,data in val.items()}
                    for n,b in cs.items():
                        if n=='released_teacher':continue
                        a=cs['released_teacher']
                        hist=Counter((t,d,u,e) for (t,d),(u,e) in zip(a,b))
                        allrows.append([ds,task,metric,level,n,[list(k)+[c] for k,c in sorted(hist.items())]])
    assert len(allrows)==352
    dest.write_bytes(gzip.compress(json.dumps(allrows,separators=(',',':')).encode(),mtime=0))
def replay(path,output=None):
    checks()
    decoded=json.loads(gzip.decompress(path.read_bytes()))
    rows=[]
    for ds,t,m,l,n,h in decoded:
        a=[];b=[]
        for x,y,u,v,c in h:
            a.extend([(x,y)]*c);b.extend([(u,v)]*c)
        p,k=exact(a,b)
        X,Y=map(sum,zip(*a));U,V=map(sum,zip(*b))
        rows.append(dict(dataset=ds,task=t,metric=m,level=l,method=n,ref_pct=200*X/Y,candidate_pct=200*U/V,p=float(p),_p=p))
        if len(rows)%44==0:distribution.cache_clear()
    for level,source in [('sentence','exact176.csv'),('group','grouped176.csv')]:
        family=[r for r in rows if r['level']==level]
        assert len(family)==176
        holm(family,'holm176')
        keys=['dataset','task','metric','method']
        ref={tuple(r[k] for k in keys):r for r in csv.DictReader((HERE/source).open())}
        for r in family:
            original=ref[tuple(r[k] for k in keys)]
            assert all(float(original[k])==r[k] for k in ('p','holm176'))
            del r['_p']
    if output:
        with output.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('PASS: 352 exact raw and adjusted probabilities match. Each family contains 176 contrasts.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();src=HERE/'paired_histograms.json.gz'
    if args.build:build(args.build,src)
    replay(src,args.output)
