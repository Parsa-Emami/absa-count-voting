"""Exact paired randomization for micro F1. Python 3.10+, standard library.
No model loading. Arguments: unpacked package root and output directory.
"""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from math import comb
from functools import lru_cache
import json,csv,sys,random
def statistic(t,n,u,m):
    # n,m include the respective constant total number of gold events.
    assert n>0 and m>0
    return abs(t*m-u*n),n*m  # half the two-sided statistic
@lru_cache(maxsize=None)
def distribution(key):
    states={(0,0):1}
    for (a,b),k in sorted(key, key=lambda item:-item[1]):
        nxt=Counter()
        for j in range(k+1):
            ways=comb(k,j)
            for (x,y),w in states.items():
                nxt[x+j*a,y+j*b]+=ways*w
        states=nxt
    return states
def exact(A,B):
    assert len(A)==len(B)
    t,n=map(sum,zip(*A));u,m=map(sum,zip(*B))
    top,bot=statistic(t,n,u,m)
    deltas=Counter((c-a,d-b) for (a,b),(c,d) in zip(A,B))
    deltas.pop((0,0),None)
    k=sum(deltas.values())
    if top==0: return Fraction(1),k
    states=distribution(tuple(sorted(deltas.items())))
    assert sum(states.values())==2**k
    extreme=0
    for (x,y),ways in states.items():
        h,l=statistic(t+x,n+y,u-x,m-y)
        if h*bot>=top*l:extreme+=ways
    return Fraction(extreme,2**k),k
def brute(A,B):
    def value(A,B):
        h,l=statistic(*map(sum,zip(*A)),*map(sum,zip(*B)))
        return Fraction(h,l)
    v=value(A,B)
    return Fraction(sum(value([b if s else a for a,b,s in zip(A,B,mask)],
                              [a if s else b for a,b,s in zip(A,B,mask)])>=v
                        for mask in product([0,1],repeat=len(A))),2**len(A))
def holm(rows,name):
    peak=Fraction(0)
    for j,row in enumerate(sorted(rows,key=lambda r:r['_p'])):
        peak=min(1,max(peak,row['_p']*(len(rows)-j)))
        row[name]=float(peak)
def checks():
    rng=random.Random(42)
    for n in range(1,9):
        for _ in range(10):
            def draw():
                return [(rng.randint(0,2),rng.randint(4,6)) for i in range(n)]
            a,b=draw(),draw()
            assert exact(a,b)[0]==brute(a,b)==exact(b,a)[0]
    x=[{'_p':Fraction(i,100)} for i in (4,1,3)]
    holm(x,'h');assert [r['h'] for r in x]==[.06,.03,.06]
def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]
def inputs(rows,metric):
    out=[]
    for r in rows:
        a,b=Counter(r['prediction']),Counter(r['gold'])
        if metric=='set':
            a,b=Counter(a.keys()),Counter(b.keys())
        out.append((sum((a&b).values()),sum(a.values())+sum(b.values())))
    return out
def run(P,O):
    checks();O.mkdir(exist_ok=True,parents=True)
    prev={(r['dataset'],r['task'],r['metric'],r['method']):r for r in csv.DictReader((P/'07_Tables/hybrid_randomization_tests.csv').open())}
    rows=[];additional=[]
    for ds,task in product(['rest-16','GERestaurant'],['acsa','acd']):
        folders=['hybrid_v3','consensus_v3_1','consensus_ablation_v3_1']
        data={}
        for folder in folders:
            for f in sorted((P/'05_Experiments'/folder/(ds+'_'+task)).glob('predictions_2026_*.jsonl')):
                name=f.stem.removeprefix('predictions_2026_');assert name not in data
                data[name]=read(f)
        assert len(data)==23
        ref='released_teacher';final='consensus_anchored_hybrid'
        assert all([(r['id'],r['gold']) for r in a]==[(r['id'],r['gold']) for r in data[ref]] for a in data.values())
        for metric in ['multiset','set']:
            counts={name:inputs(a,metric) for name,a in data.items()}
            for base,name in [(ref,m) for m in counts if m!=ref]+[('consensus_only',final)]:
                p,k=exact(counts[base],counts[name])
                a,b=map(sum,zip(*counts[base]));c,d=map(sum,zip(*counts[name]))
                rec=dict(dataset=ds,task=task,metric=metric,base=base,method=name,gain_pp=200*(c/d-a/b),
                         varying_rows=k,exact_numerator=p.numerator,exact_denominator=p.denominator,p=float(p),_p=p)
                if base==ref:
                    old=prev[(ds,task,metric,name)]
                    rec.update(mc_p=old['p_raw'],mc_holm176=old['p_holm_all_176'])
                    rows.append(rec)
                else:additional.append(rec)
    orig=[r for r in rows if not r['method'].startswith('final_')]
    subset=[r for r in rows if r['method']==final]
    assert (len(rows),len(orig),len(subset),len(additional))==(176,136,8,8)
    holm(rows,'holm176');holm(orig,'holm136');holm(subset,'holm8');holm(additional,'holm8_extra')
    for name,arr in [('exact176',rows),('correction_vs_vote',additional)]:
        for r in arr: del r['_p']
        with (O/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(dict.fromkeys(k for r in arr for k in r)))
            w.writeheader();w.writerows(arr)
    print('PASS: 80 brute-force checks, symmetry, Holm example, 176 primary and 8 incremental comparisons.')
    for r in subset:print(r['dataset'],r['task'],r['metric'],*[round(r[k],8) for k in ['p','holm176','holm136','holm8']])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
