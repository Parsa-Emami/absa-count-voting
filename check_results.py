"""Audit public aggregates with Python 3.10+ standard library, no raw data or network."""
from pathlib import Path
import csv,json,hashlib,math
P=Path(__file__).resolve().parent
def read(f):
    with (P/f).open(encoding='utf-8',newline='') as h:return list(csv.DictReader(h))
def check(x,y):
    if not math.isclose(float(x),float(y),abs_tol=1.e-10):raise AssertionError((x,y))
def holm(rows,k,adj):
    v=0.
    for i,r in enumerate(sorted(rows,key=lambda r:float(r[k]))):
        v=min(1.,max(v,(len(rows)-i)*float(r[k])));check(v,r[adj])
def locks(D):
    for line in D.read_text().splitlines():
        sha,n=line.split(None,1);check_hash=hashlib.sha256((D.parent/n.strip()).read_bytes()).hexdigest()
        assert sha==check_hash,n
for f in ['11_External/locked.sha256','11_External/prediction_lock.sha256','12_Transfer/frozen.sha256']:locks(P/f)
print('Verified local analysis and prediction locks')
e='11_External/results/'
M={(r['case'],r['method']):r for r in read(e+'metrics.csv')};assert len(M)==840
for r in M.values():
    tp=int(r['tp']);a,b,c,d,x,y=[int(r[k]) for k in 'first_tp first_fp first_fn extra_tp extra_fp extra_fn'.split()]
    check(tp,a+d);check(a+b+d+x,r['predicted']);check(a+c+d+y,r['opinions'])
    check(2*tp/(2*tp+b+c+x+y),r['multiset']);check(2*a/(2*a+b+c),r['presence'])
def value(c,m):
    if m=='mean_selected':return sum(value(c,'selected_'+s) for s in ['2026','11','23','37','53'])/5
    return float(M[c,m]['multiset'])
contr=read(e+'contrasts.csv');assert len(contr)==168
for r in contr:check(value(r['case'],r['A'])-value(r['case'],r['B']),r['delta'])
q=read(e+'primary.csv');assert len(q)==6;holm(q,'p','holm')
assert sum(int(M[r['case'],'uniform']['n']) for r in q)==3222
assert all(float(r['holm'])==1. and int(M[r['case'],'selected_2026']['changed_vs_vote'])==0 for r in q)
print('Verified 840 lexical scores and 168 paired contrasts')
p='12_Transfer/outputs/';rows=read(p+'primary.csv');means=read(p+'five_seed_means.csv');seeds=read(p+'seed_scores.csv')
assert len(seeds)==315 and len(rows)==7 and sum(int(r['items']) for r in rows)==6492
for m in means:
    items=[r for r in seeds if all(r[k]==m[k] for k in ['panel','method','target'])];assert len(items)==5
    for metric in ['set_f1','multiset_f1']:check(sum(float(r[metric]) for r in items)/5,m[metric])
for r in rows:
    for key in ['vote3','direct','same3']:
        check(r[key],next(m['set_f1'] for m in means if m['panel']==r['panel'] and m['target']=='acd' and m['method']==key))
    check(100*(float(r['vote3'])-float(r['direct'])),r['gain_pp'])
    check(100*(float(r['vote3'])-float(r['same3'])),r['vote_minus_same_pp'])
    check((1+int(r['extreme']))/(1+int(r['swaps'])),r['p'])
holm(rows,'p','p_holm7')
print('Verified 315 seed scores against 63 means, 7 panel differences and Holm correction')
for folder in ['13_Spanish','14_MAMS']:
    f=folder+'/results/';r=read(f+'metrics.csv');g=read(f+'contrasts.csv')
    key=lambda a,m:(a.get('task'),a.get('cohort'),m)
    z={key(i,i['method']):i for i in r}
    for a in r:
        check(2*(int(a['first_tp'])+int(a['extra_tp']))/(int(a['opinions'])+int(a['pred_total'])),a['multi'])
    for a in g:
        x=[float(z[key(a,a[k])][a.get('measure','multi')]) for k in ['first','second']]
        check(100*(x[0]-x[1]),a['delta_pp'])
    if folder.startswith('13'):
        b=[a for a in g if a['cohort']=='all'];assert len(b)==8;holm(b,'p','holm8')
    print('Verified',folder,len(r),'metric rows and',len(g),'contrasts')
print('PASS. These checks establish internal consistency. Reproduce models separately with authorized inputs.')
