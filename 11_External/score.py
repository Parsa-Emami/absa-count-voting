"""Separate test scorer. Verify receipts and fixed program before scoring."""
from train import *
def units(pred,gold,group):
    tp=np.minimum(pred,gold).sum(1);den=pred.sum(1)+gold.sum(1)
    return np.stack([np.bincount(group,weights=x).astype('int64') for x in [2*tp,den]],axis=1)
def ratio(x,y):
    return np.divide(x,y,out=np.zeros_like(x,dtype=float),where=y!=0)
def swap(A,B):
    # Only informative groups need signs. Derive the second score from the fixed joint total.
    diff=A-B;diff=diff[(diff!=0).any(1)]
    n=len(diff);R=2**n if n<=16 else 100000
    rng=np.random.default_rng(8653);As=A.sum(0);Bs=B.sum(0)
    def delta(x,y):
        return np.abs(ratio(x[...,0],x[...,1])-ratio(y[...,0],y[...,1]))
    observed=delta(As,Bs);extreme=0
    for offset in range(0,R,1000):
        size=min(1000,R-offset)
        bits=(((offset+np.arange(size)[:,None])>>np.arange(n))&1 if n<=16 else rng.integers(2,size=(size,n)))
        Z=bits@diff;extreme+=int((delta(As-Z,Bs+Z)>=observed-1e-14).sum())
    return n,R,extreme/R if n<=16 else (1+extreme)/(1+R)
def boot(U):
    rng=np.random.default_rng(109);m=len(U);v=U.reshape(m,-1).astype(float);q=[]
    for it in range(20):
        idx=rng.integers(0,m,(500,m))
        W=np.zeros((500,m));np.add.at(W,(np.arange(500)[:,None],idx),1)
        y=(W@v).reshape(500,-1,2);q.append(ratio(y[:,:,0],y[:,:,1]))
    return np.concatenate(q,axis=0)
def score(d,l,j,root,work,record):
    a,b,c=split(root,d,l,True);case=record['case']
    p=np.load(work/(case+'.npz'),allow_pickle=False);pred={m:p[m].astype(int) for m in p.files}
    L=sorted({proj(t,j) for _,o in a for t in o})
    extra=sorted({proj(t,j) for _,o in c for t in o}-set(L));total=L+extra
    G=cnt(c,total,j);G1=cnt(c,total,j,True)
    assert G.sum()==sum(len(o) for _,o in c)
    assert int(record['test'])==len(c)
    group=np.unique([key(x) for x,o in c],return_inverse=True)[1]
    E=G.sum(1)==0;rows=[];detail=[];ranges=[];U={}
    for m,P in pred.items():
        assert P.shape==(len(c),len(L))
        P=np.pad(P,((0,0),(0,len(extra))))
        r,s,t=stats(P,G,len(total));pp=P>0;gg=G>0
        ae=P-pp;be=G-gg;tp=np.minimum(ae,be).sum()
        assert (pp&gg).sum()+tp==np.minimum(P,G).sum()
        rows.append(dict(case=case,method=m,n=len(c),groups=group.max()+1,opinions=G.sum(),unseen=G[:,len(L):].sum(),over_cap=(G.max(1)>7).sum(),repeated_rows=(G.max(1)>1).sum(),duplicate_triples=(G-G1).sum(),empty=E.sum(),empty_fp_rows=(P[E].sum(1)>0).sum(),predicted=P.sum(),multiset=r,presence=s,macro=t,unique_gold_triples_f1=f(P,G1),exact=(P==G).all(1).mean(),tp=np.minimum(P,G).sum(),first_tp=(pp&gg).sum(),first_fp=(pp&~gg).sum(),first_fn=(~pp&gg).sum(),extra_tp=tp,extra_fp=ae.sum()-tp,extra_fn=be.sum()-tp,changed_vs_vote=(pred[m]!=pred['uniform']).any(1).sum()))
        if m in ['selected_2026','uniform','direct']:
            for k,label in enumerate(total):
                detail.append(dict(case=case,method=m,label=' | '.join(map(str,label)),train_seen=k<len(L),gold=G[:,k].sum(),pred=P[:,k].sum(),tp=np.minimum(G[:,k],P[:,k]).sum(),f1=f(G[:,k],P[:,k])))
        U[m]=units(P,G,group)
    names=list(U);z=boot(np.stack(list(U.values()),1))
    targets=['selected_2026','uniform','weighted_2026','direct','single_2026','same']
    for a1,b1 in [(targets[i],targets[h]) for i,h in [(0,1),(0,2),(0,3),(0,4),(1,3),(1,5)]]+[('mean_selected','uniform')]:
        def sample(m):
            tags=['selected_'+str(s) for s in S] if m=='mean_selected' else [m]
            return z[:,[names.index(t) for t in tags]].mean(axis=1),np.mean([r['multiset'] for r in rows if r['method'] in tags])
        qa,ma=sample(a1);qb,mb=sample(b1);lo,hi=np.percentile(qa-qb,[2.5,97.5])
        primary=a1=='selected_2026' and b1=='uniform' and j==0 and l=='en'
        h,R,p=swap(U[a1],U[b1]) if primary else ('','','')
        ranges.append(dict(case=case,A=a1,B=b1,delta=ma-mb,lo=lo,hi=hi,informative=h,draws=R,p=p,holm=''))
    return rows,detail,ranges
def verify(work,out):
    for line in (H/'locked.sha256').read_text().splitlines():
        sha,name=line.split('  ');assert digest(H/name)==sha,name
    records=list(csv.DictReader((out/'frozen_predictions.csv').open()));assert len(records)==24
    for r in records:
        with np.load(work/(r['case']+'.npz'),allow_pickle=False) as z:
            assert hashlib.sha256(b''.join(z[k].tobytes() for k in z.files)).hexdigest()==r['predictions_sha256']
    return records
if __name__=='__main__':
    root,work,out=map(Path,sys.argv[1:]);inputs(root);records=verify(work,out)
    allrows=[];labels=[];contrasts=[]
    for r in records:
        d,l,task=r['case'].split('_');x,y,z=score(d,l,T.index(task),root,work,r)
        allrows+=x;labels+=y;contrasts+=z
    family=sorted((r for r in contrasts if r['p']!=''),key=lambda r:r['p']);assert len(family)==6
    v=0.
    for i,r in enumerate(family):
        v=min(1.,max(v,(6-i)*r['p']));r['holm']=v
    save(out/'metrics.csv',allrows);save(out/'labels.csv',labels);save(out/'contrasts.csv',contrasts);save(out/'primary.csv',family)
