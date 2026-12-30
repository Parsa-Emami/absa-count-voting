"""Post-freeze independent count arithmetic and tie-bound checks. Requires private local predictions."""
from source import *
from collections import Counter
import numpy as np,csv
from fractions import Fraction
def independent(root,work,out):
    results={(r['case'],r['method']):r for r in csv.DictReader((out/'metrics.csv').open())}
    totals=[]
    for d in dom:
        for l in ['en','de']:
            a,b,c=split(root,d,l,True)
            def get(y,j):return [tuple(t[1:2+j]) for t in y]
            assert all(t[2] in ('neutral','negative','positive','conflict') for x,y in c for t in y)
            for j in (0,1):
                task=['acd','acsa'][j];case=d+'_'+l+'_'+task
                labels=sorted({z for x,y in a for z in get(y,j)})
                gold=Counter((i,z) for i,(x,y) in enumerate(c) for z in get(y,j))
                p=np.load(work/(case+'.npz'),allow_pickle=False)
                for method in p.files:
                    r=results.pop((case,method));h=p[method];ii,kk=h.nonzero()
                    z=Counter({(i,labels[k]):int(h[i,k]) for i,k in zip(ii.tolist(),kk.tolist())})
                    hits=(z&gold).total();shared=len(z.keys()&gold.keys())
                    assert abs(float(r['multiset'])-2*hits/(z.total()+gold.total()))<1e-12
                    assert abs(float(r['presence'])-2*shared/(len(z)+len(gold)))<1e-12
                    assert hits==int(r['tp']) and hits-shared==int(r['extra_tp'])
                    assert int(r['extra_fp'])==z.total()-len(z)-hits+shared
                    assert int(r['extra_fn'])==gold.total()-len(gold)-hits+shared
                u=p['uniform'];s=p['strict'];x=p['selected_2026'];assert np.all(s<=u)
                for seed in [2026,11,23,37,53]:
                    v=p['selected_'+str(seed)];assert np.all((s<=v)&(v<=u))
                totals.append([case,len(c),int((u!=s).any(1).sum()),int(u.sum()-s.sum()),int(u.sum()-x.sum()),int((x!=u).any(1).sum()),sum((p['selected_'+str(seed)]!=u).any() for seed in [2026,11,23,37,53])])
    assert not results
    with (out/'tie_audit.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','rows','tie_rows','tie_levels','removed_levels_2026','changed_rows_2026','nonidentical_splits']);w.writerows(totals)
    print('PASS independent Counter scoring, first and excess counts, and 120 correction bounds')
def proof():
    for V in (2,4,6):
        for i in range(V+1):
            u=Fraction(i,V)
            for lam in [Fraction(1,10),Fraction(1,4)]:
                for q in [Fraction(1,100000),Fraction(49,100),Fraction(1,2),Fraction(99,100),Fraction(99999,100000)]:
                    h=(1-lam)*u+lam*q>=Fraction(1,2)
                    assert h==(2*i>V or (2*i==V and q>=Fraction(1,2)))
    assert parse("[['Eve's dish', 'quality', 'POS']]")==[("eve's dish",'quality','positive')]
    assert parse("[[Kurs', 'Course', 'Neu ']]")==[('kurs','course','neutral')]
    assert key(' A\u200d- b')==key('ＡＢ')
    print('PASS rational tie check, parser and canonicalization')
if __name__=='__main__':proof();independent(*map(Path,sys.argv[1:]))
