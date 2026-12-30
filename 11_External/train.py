"""Train on train and dev, predict from held-out text only. Usage in README."""
from source import *
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
import numpy as np, time, resource, platform, scipy, sklearn, itertools, csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.linalg import cho_solve,cho_factor
S=[2026,11,23,37,53];T=['acd','acsa','status']
def fold(x,s):return int(hashlib.sha256((str(s)+'\0'+key(x)).encode()).hexdigest()[:16],16)%5
def proj(a,j):
    t,c,p=a
    return (c,p,int(t not in ['','null']))[:j+1]
def cnt(rows,L,j,unique=False):
    loc={a:k for k,a in enumerate(L)}
    Y=np.zeros((len(rows),len(L)),dtype=int)
    for i,(x,o) in enumerate(rows):
        for a in set(o) if unique else o:
            z=proj(a,j)
            if z in loc:Y[i,loc[z]]+=1
    return Y
def f(a,b):
    z=a.sum()+b.sum()
    return float(2*np.minimum(a,b).sum()/z) if z else 0.
def stats(a,b,k):
    aa=a>0;bb=b>0;den=(aa.sum(0)+bb.sum(0))[:k];num=2*(aa&bb).sum(0)[:k]
    return f(a,b),f(aa,bb),float(np.divide(num,den,out=np.zeros(k),where=den>0).mean())
def ok(sc,b):
    return sc[1]>=b[1]-1e-12 and sc[2]>=b[2]-.005-1e-12
def save(p,rows):
    with p.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def views(a,b,txt,L):
    x=[t for t,o in a];n=len(x);tr=np.array([fold(t,71)>0 for t in x]);idx=np.where(tr)[0];val=np.where(~tr)[0]
    Y=[cnt(a,u,j) for j,u in enumerate(L)]
    R=np.column_stack(Y);lc,lev=np.where(R.max(0)[:,None]>np.arange(7))
    B=(R[:,lc]>lev).astype(float)
    offsets=np.cumsum([0]+[len(z) for z in L]);pool=[[],[]];sparse=[[],[]];grids=[];sim=0
    for mode,opt in enumerate([dict(ngram_range=(1,2),max_features=12000),dict(analyzer='char_wb',ngram_range=(3,5),max_features=16000)]):
        vec=TfidfVectorizer(**opt,min_df=2,sublinear_tf=True)
        X=vec.fit_transform(x);U=vec.transform(txt)
        K=(X@X.T).toarray();G=(U@X.T).toarray();sim=sim+(.6 if mode==0 else .4)*G
        K[np.diag_indices(n)]+=.5
        raw=np.vstack((K[np.ix_(val,idx)]@cho_solve(cho_factor(K[np.ix_(idx,idx)]),B[idx]),G@cho_solve(cho_factor(K),B)))
        for j,labels in enumerate(L):
            mask=(lc>=offsets[j])&(lc<offsets[j+1]);i=lc[mask]-offsets[j];r=lev[mask]
            P=np.zeros((len(raw),len(labels),r.max()+1))
            P[:,i,r]=raw[:,mask];P=np.minimum.accumulate(np.clip(P,0,1),axis=2)
            t=max(np.arange(1,13)/20,key=lambda t:(f((P[:len(val)]>=t).sum(2),Y[j][val]),t));grids.append(float(t))
            Q=P[len(val):];z=(Q>=t).sum(2)
            for k in range(min(j+1,2)):
                if j==k:sparse[k].append(Q[:,:,0])
                ix={u:m for m,u in enumerate(L[k])}
                v=np.zeros((len(z),len(ix)),int)
                for m,u in enumerate(labels):v[:,ix[u[:k+1]]]+=z[:,m]
                pool[k].append(v)
    ids=np.argsort(-sim,axis=1,kind='stable')[:,:15];w=np.take_along_axis(sim,ids,axis=1)**4
    return pool,sparse,ids,w,grids,Y
def design(v,sp,ids,w,A):
    cap=np.arange(1,8)
    ix=np.nonzero(v.max(2)[:,:,None]>=cap)
    a,b,c=ix;z=v[a,b];g=z>c[:,None];u=g.mean(1)
    def logit(x):
        p=np.clip(x,1e-4,1-1e-4)
        return np.log(p/(1-p))
    prior=(A[:,:,None]>=cap).mean(0)[b,c]
    near=(((A[ids[a],b[:,None]]>c[:,None])*w[a]).sum(1)+.01*prior)/(w[a].sum(1)+.01)
    s,t=[p[a,b] for p in sp]
    X=np.column_stack([g,z/7,u,g.std(1),np.log1p(c+1),logit(prior),logit(s),logit(t),abs(s-t),logit(near)])
    return ix,u,X
def run(d,l,root,work):
    start=time.perf_counter()
    a,b,c=split(root,d,l);assert all(o is None for x,o in c)
    txt=[x for x,o in b+c];m=len(b)
    L=[sorted(set(proj(t,j) for _,o in a for t in o)) for j in range(3)]
    pool,sparse,ids,w,grids,Y=views(a,b,txt,L)
    et=time.perf_counter();track=[];records=[]
    for j in [0,1]:
        name=d+'_'+l+'_'+T[j];A=Y[j];k=len(L[j])
        D=L[j]+sorted({proj(t,j) for _,o in b for t in o}-set(L[j]));G=cnt(b,D,j);pad=len(D)-k
        vraw=np.stack(pool[j],2);v=vraw.clip(max=7);nv=v.shape[2]
        direction=[0,nv//2];ix,u,X=design(v,sparse[j],ids,w,A);aa,bb,cc=ix
        def decode(p,t):
            y=np.zeros(v.shape[:2],int);np.add.at(y,(aa,bb),p>=t);return y
        def sc(h,rows):
            return stats(np.pad(h[rows],((0,0),(0,pad))),G[rows],k)
        base=decode(u,.5);direct=vraw[:,:,0]
        assert np.array_equal(base,np.sort(v,axis=2)[:,:,nv//2])
        data=dict(direct=direct,uniform=base,strict=decode(u,.500000001),same=v[:,:,direction].max(2),binary=(base>0).astype(int))
        for p,q in itertools.combinations(range(nv),2):
            if int(p in direction)+int(q in direction)==1:data[f'mix{p}{q}']=np.maximum(v[:,:,p],v[:,:,q])
        for s in S:
            fit=np.where([fold(x,s)<3 for x,_ in b])[0];cal=np.setdiff1d(np.arange(m),fit)
            assert len(fit)>=20 and len(cal)>=20
            def keep(method,p):data[method+'_'+str(s)]=p
            single=max(range(nv),key=lambda i:sc(vraw[:,:,i],cal)[:2])
            keep('single',vraw[:,:,single])
            weights=np.array([max(.05,sc(vraw[:,:,i],fit)[0])**4 for i in range(nv)])
            wp=np.average(v[aa,bb]>cc[:,None],axis=1,weights=weights)
            wt=max(np.arange(6,15)/20,key=lambda t:sc(decode(wp,t),cal)[0])
            keep('weighted',decode(wp,wt))
            sel=np.isin(aa,fit);y=G[aa[sel],bb[sel]]>cc[sel];anc=sc(direct,cal);bs=sc(base,cal)
            for variant,excl in [('selected',[]),('no_retrieval',[-1]),('no_sparse',[-4,-3,-2]),('no_prior',[-5]),('votes_only',[-5,-4,-3,-2,-1])]:
                if s!=2026 and variant!='selected':continue
                xx=np.delete(X,excl,axis=1) if excl else X
                xx=StandardScaler().fit(xx[sel]).transform(xx)
                best=anc[0];chosen=None;free=direct;C0=t0=None
                for C in [.01,.1,1.]:
                    if len(np.unique(y))==2:
                        q=LogisticRegression(C=C,solver='liblinear',max_iter=1000,random_state=2026).fit(xx[sel],y).predict_proba(xx)[:,1]
                    else:q=np.full(len(aa),float(y[0]) if len(y) else 0.)
                    for i in range(1,7):
                        z=np.where(cc==i)[0];q[z]=np.minimum(q[z],q[z-1])
                    for t in np.arange(5,16)/20:
                        h=decode(q,t);r=sc(h,cal)
                        if r[0]>best+1e-12 and ok(r,anc):best,chosen,free,C0,t0=r[0],q,h,C,t
                if variant=='selected':keep('unrestricted',free)
                score=bs[0];fixed=base;lam=0.
                if chosen is not None:
                    for lam0 in [.1,.25]:
                        h=decode((1-lam0)*u+lam0*chosen,.5);r=sc(h,cal)
                        if r[0]>score+1e-12 and ok(r,bs):score,fixed,lam=r[0],h,lam0
                keep(variant,fixed)
                records.append(dict(case=name,seed=s,variant=variant,fit=len(fit),cal=len(cal),best_view=single,weighted_threshold=wt,C=C0,theta=t0,weight=lam,uniform_cal=bs[0],selected_cal=score))
        z={method:p[m:].astype('uint16') for method,p in data.items()}
        np.savez_compressed(work/(name+'.npz'),**z)
        track.append(dict(case=name,train=len(a),dev=len(b),test=len(c),features=k,n_views=nv,decisions=len(z),predictions_sha256=hashlib.sha256(b''.join(x.tobytes() for x in z.values())).hexdigest()))
    return records,track,dict(corpus=d+'_'+l,thresholds=json.dumps(grids),expert_seconds=et-start,analysis_seconds=time.perf_counter()-et,peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    root,work,out=map(Path,sys.argv[1:]);inputs(root);work.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
    assert not list(work.glob('*.npz'))
    sels=[];receipts=[];cost=[]
    for d in dom:
        for l in ['en','de']:
            a,b,c=run(d,l,root,work);sels+=a;receipts+=b;cost+=[c];print(c,flush=True)
    save(out/'calibration.csv',sels);save(out/'frozen_predictions.csv',receipts);save(out/'resource.csv',cost)
    (out/'environment.txt').write_text(str([platform.platform(),platform.python_version(),np.__version__,scipy.__version__,sklearn.__version__])+'\n')
