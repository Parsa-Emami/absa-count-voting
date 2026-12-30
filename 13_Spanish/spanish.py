"""Independent Spanish stress test for ordinal voting. Nothing is deserialized."""
import os
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"]:
    os.environ[key]="1"

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from sources import read, DIGESTS

SEED = 2026
CAP = 7
LEVELS = np.arange(1, CAP+1)
ENCODINGS = ("acd","acsa","split")
CATEGORIES = ("AMBIENCE#GENERAL","DRINKS#PRICES","DRINKS#QUALITY","DRINKS#STYLE_OPTIONS",
              "FOOD#PRICES","FOOD#QUALITY","FOOD#STYLE_OPTIONS","LOCATION#GENERAL",
              "RESTAURANT#GENERAL","RESTAURANT#MISCELLANEOUS","RESTAURANT#PRICES","SERVICE#GENERAL")
POLARITY = ("negative","neutral","positive")
WIDTH = {"acd":12,"acsa":36,"split":72}
METHODS = ("single","uniform","weighted","selected")
CONTRASTS = (("selected","single"),("selected","uniform"),("selected","weighted"),("uniform","single"))
FOLDER = Path(__file__).resolve().parent

def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())

@dataclass
class Row:
    review: str
    text: str
    counts: np.ndarray
    eligible: bool

def load(folder, split):
    xml = read(folder,split)
    rows = []
    for review in xml.findall("Review"):
        RID = review.attrib["rid"]
        for sentence in review.findall(".//sentence"):
            labels = np.zeros((12,3,2),dtype=int)
            ok = sentence.get("OutOfScope")!="TRUE"
            for opinion in sentence.findall(".//Opinion"):
                polarity = opinion.attrib["polarity"]
                if polarity=="conflict" and split=="train":
                    ok = False
                    continue
                category = opinion.attrib["category"].replace("&","_")
                j = CATEGORIES.index(category)
                labels[j,POLARITY.index(polarity),int(opinion.attrib["target"]=="NULL")]+=1
            rows.append(Row(RID,sentence.findtext("text"),labels.ravel(),ok))
    return rows

def partition(rows):
    """Connected components of reviews sharing canonical sentences."""
    parent = {r.review:r.review for r in rows}
    def root(a):
        while parent[a]!=a:
            a=parent[a]
        return a
    previous = {}
    for r in rows:
        partner=previous.setdefault(norm(r.text),r.review)
        parent[root(partner)]=root(r.review)
    members=defaultdict(list)
    for key in parent:
        members[root(key)].append(key)
    bucket = {}
    for component,items in members.items():
        token="\0".join([str(SEED)]+sorted(items))
        p=int(hashlib.sha256(token.encode()).hexdigest()[:16],16)%100
        bucket[component]=int(p>=65)+int(p>=80)+int(p>=90)
    parts=[[r for r in rows if bucket[root(r.review)]==i] for i in range(4)]
    for i,part in enumerate(parts):
        assert part and not ({norm(r.text) for r in part}&{norm(r.text) for later in parts[i+1:] for r in later})
    return parts

def projection(y,task):
    return y.reshape(len(y),WIDTH[task],-1).sum(axis=-1)

def gold(rows,task):
    return projection(np.stack([r.counts for r in rows]),task)

def scores(pred,target):
    hit=np.minimum(pred,target).sum()
    multi=2*hit/max(1,pred.sum()+target.sum())
    p = pred>0
    g = target>0
    denom=(p.sum(axis=0)+g.sum(axis=0))
    numer=2*(p&g).sum(axis=0)
    return {"multi":float(multi), "presence":float(numer.sum()/max(1,denom.sum())),
            "macro":float((numer/np.maximum(1,denom)).mean())}

def summary(rows):
    return {"sentences":len(rows),"reviews":len({r.review for r in rows}),
            "empty":sum(int(not r.counts.any()) for r in rows),"opinions":sum(int(r.counts.sum()) for r in rows)}

def texts(rows):
    return [unicodedata.normalize("NFKC",r.text) for r in rows]

def vectorizers(rows):
    options=dict(min_df=2,sublinear_tf=True,dtype=np.float32)
    pair=[TfidfVectorizer(ngram_range=(1,2),max_features=12000,**options),
          TfidfVectorizer(ngram_range=(3,5),analyzer="char_wb",max_features=16000,**options)]
    return [v.fit(texts(rows)) for v in pair]

def transform(pair,rows):
    return [v.transform(texts(rows)) for v in pair]

class Bank:
    """Binary threshold models per level, using only within-training features."""
    def __init__(self,X,y):
        self.k=y.shape[1]
        self.fits={}
        for j in range(self.k):
            for level in LEVELS:
                binary=(y[:,j]>=level)
                n=int(binary.sum())
                if n==0:
                    break
                if n==len(y):
                    self.fits[j,level]=1.
                else:
                    weight=min(12.,np.sqrt((len(y)-n)/n))
                    clf=LogisticRegression(C=3.,solver="liblinear",max_iter=1000,random_state=SEED,
                                           class_weight={0:1.,1:weight})
                    self.fits[j,level]=clf.fit(X,binary.astype(int))

    def raw(self,X):
        prob=np.zeros((X.shape[0],self.k,CAP))
        for (j,level),model in self.fits.items():
            prob[:,j,level-1]=model if isinstance(model,float) else model.predict_proba(X)[:,1]
        return np.minimum.accumulate(prob,axis=2)

    def calibrate(self,X,y):
        prob=self.raw(X)
        trials=[(scores((prob>=t/1000).sum(axis=-1),y)["multi"],t/1000) for t in range(50,951,25)]
        self.f1,self.threshold=max(trials)
        return (prob>=self.threshold).sum(axis=-1)

def train_experts(train,cal):
    vec=vectorizers(train)
    features=transform(vec,train)
    xcal=transform(vec,cal)
    banks={}
    calibrated={}
    for code in ENCODINGS:
        y=gold(train,code)
        for i in range(2):
            key=(code,i)
            banks[key]=Bank(features[i],y)
            calibrated[key]=banks[key].calibrate(xcal[i],gold(cal,code))
    return vec,features,banks,calibrated

def support_arrays(predictions,task):
    columns=[np.minimum(CAP,projection(values,task)) for (code,_),values in predictions.items()
             if WIDTH[code]>=WIDTH[task]]
    return np.stack(columns,axis=-1)

def measure_reliability(proposals,task,cal):
    votes=support_arrays(proposals,task)
    truth=gold(cal,task)
    rel=np.array([scores(v,truth)["multi"] for v in votes.transpose(2,0,1)])
    names=[code+("_word" if i==0 else "_char") for code,i in proposals if WIDTH[code]>=WIDTH[task]]
    assert rel.sum()>0
    return rel,names

def retrieve(rows,train,query,training,target):
    """Training-only smoothed ordinal probabilities for matching neighbors."""
    prior=(target[...,None]>=LEVELS).mean(axis=0)
    trainkeys=np.array([norm(r.text) for r in train])
    blocks=[]
    for start in range(0,len(rows),100):
        sim=sum(q*(X[start:start+100]@T.T).toarray() for q,X,T in zip((.6,.4),query,training))
        for row,cosines in zip(rows[start:start+100],sim):
            valid=np.flatnonzero(trainkeys!=norm(row.text))
            idx=valid[np.argsort(-cosines[valid],kind="stable")[:15]]
            mass=np.maximum(cosines[idx],0).astype(float)**4
            totals=(mass[:,None,None]*(target[idx,:,None]>=LEVELS)).sum(axis=0)
            blocks.append((totals+.01*prior)/(mass.sum()+.01))
    return np.stack(blocks),prior

def logodds(values):
    p=np.clip(values,1e-4,1-1e-4)
    return np.log(p/(1-p))

def make_inputs(rows,task,train,vec,features,banks):
    X=transform(vec,rows)
    probabilities={key:model.raw(X[key[1]]) for key,model in banks.items() if WIDTH[key[0]]>=WIDTH[task]}
    predicted={key:(arr>=banks[key].threshold).sum(axis=-1) for key,arr in probabilities.items()}
    tensor=support_arrays(predicted,task)
    flags=(tensor[:,:,None,:]>=LEVELS[:,None])
    vote=flags.mean(axis=-1)
    word,char=[probabilities[task,i][:,:,0] for i in range(2)]
    knn,prior=retrieve(rows,train,X,features,gold(train,task))
    supported=vote>0
    i,j,k=np.where(supported)
    design=np.column_stack((flags[supported], tensor[i,j,:]/CAP, vote[supported],
                            flags[supported].std(axis=-1), np.log1p(k+1), logodds(prior[j,k]),
                            logodds(word[i,j]),logodds(char[i,j]),abs(word[i,j]-char[i,j]),
                            logodds(knn[supported])))
    return tensor,vote,design

class Correction:
    def __init__(self,batch,target):
        _,vote,X=batch
        y=(target[...,None]>=LEVELS)[vote>0].astype(int)
        self.constant=None
        if len(np.unique(y))<2:
            self.constant=float(y.mean()) if len(y) else 0.
        else:
            self.scale=StandardScaler().fit(X)
            self.model=LogisticRegression(C=.1,solver="liblinear",max_iter=1000,
                                          random_state=SEED).fit(self.scale.transform(X),y)
    def predict(self,batch):
        _,vote,X=batch
        q=np.zeros_like(vote)
        if len(X):
            q[vote>0]=self.constant if self.constant is not None else self.model.predict_proba(self.scale.transform(X))[:,1]
        return np.minimum.accumulate(q,axis=2)

def decode(vote,probs,w):
    return (((1-w)*vote+w*probs)>=.5).sum(axis=2)

def choose_weight(vote,prob,target):
    base=scores(decode(vote,prob,0),target)
    best=base["multi"]
    chosen=0.
    log=[]
    for w in (0.,.1,.25):
        met=scores(decode(vote,prob,w),target)
        ok=(met["presence"]>=base["presence"]-1e-12 and met["macro"]>=base["macro"]-.005-1e-12)
        if ok and met["multi"]>best+1e-12:
            best,chosen=met["multi"],w
        log.append(dict(weight=w,eligible=ok,**met))
    return chosen,log

def train_model(rows):
    parts=partition([r for r in rows if r.eligible])
    train,cal,fit,select=parts
    vec,features,banks,proposals=train_experts(train,cal)
    receipt={"inputs":DIGESTS,"split":dict(zip(("train","expert_cal","fit","weight"),map(summary,parts))),
             "thresholds":{k+("_word" if i==0 else "_char"):f.threshold for (k,i),f in banks.items()}}
    bundles={}
    for task in ("acd","acsa"):
        rel,names=measure_reliability(proposals,task,cal)
        component=(task,train,vec,features,banks)
        training=make_inputs(fit,*component)
        model=Correction(training,gold(fit,task))
        selection=make_inputs(select,*component)
        weight,log=choose_weight(selection[1],model.predict(selection),gold(select,task))
        receipt[task]={"view_scores":dict(zip(names,rel.tolist())),"single":names[np.argmax(rel)],
                       "weight":weight,"trials":log}
        bundles[task]=(component,model,rel,weight)
    return bundles,receipt

def infer(rows,bundle):
    component,model,rel,weight=bundle
    batch=make_inputs(rows,*component)
    tensor,vote,_=batch
    weighted=np.average(tensor[:,:,None,:]>=LEVELS[:,None],axis=-1,weights=rel)
    return {"single":tensor[:,:,np.argmax(rel)],"uniform":(vote>=.5).sum(axis=2),
            "weighted":(weighted>=.5).sum(axis=2),"selected":decode(vote,model.predict(batch),weight)}

def cohorts(all_train,all_test):
    tr={norm(r.text) for r in all_train}
    sequences=defaultdict(list)
    for r in all_test:
        sequences[r.review].append(norm(r.text))
    dropped,seen=set(),set()
    for rid,words in sequences.items():
        if tr.intersection(words) or tuple(words) in seen:
            dropped.add(rid)
        seen.add(tuple(words))
    rows=[r for r in all_test if r.eligible]
    return rows,{"all":np.ones(len(rows),dtype=bool),
                 "strict":np.array([r.review not in dropped for r in rows]),
                 "opinion_only":np.array([r.counts.any() for r in rows])}

def grouped(pred,target,ids):
    arr=np.zeros((ids.max()+1,2),dtype=np.int64)
    np.add.at(arr[:,0],ids,np.minimum(pred,target).sum(axis=1))
    np.add.at(arr[:,1],ids,(pred+target).sum(axis=1))
    return arr

def rate(pair):
    return 200*pair[...,0]/np.maximum(1,pair[...,1])

def resample(data,rng,n=20_000):
    n_groups=len(data["single"])
    compact=np.column_stack(list(data.values()))
    blocks=[]
    for i in range(0,n,500):
        draws=rng.integers(0,n_groups,(min(n-i,500),n_groups))
        z=compact[draws].sum(axis=1).reshape(len(draws),len(data),2)
        blocks.append(rate(z))
    return dict(zip(data,np.vstack(blocks).T))

def swap_p(a,b,rng,n=99_999):
    """Whole-review label swaps. Compare rational distances by exact integer arithmetic."""
    sa,sb=a.sum(axis=0),b.sum(axis=0)
    num=abs(sa[0]*sb[1]-sb[0]*sa[1])
    if num==0:
        return 1.
    den=sa[1]*sb[1]
    assert int(sa[1]+sb[1])**4<np.iinfo(np.int64).max
    diff=(a-b)[np.any(a!=b,axis=1)]
    extreme=0
    for i in range(0,n,1000):
        delta=rng.integers(0,2,(min(n-i,1000),len(diff)),dtype=np.int8)@diff
        x=sa-delta
        y=sb+delta
        left=abs(x[:,0]*y[:,1]-y[:,0]*x[:,1])*den
        right=num*x[:,1]*y[:,1]
        extreme+=int(np.count_nonzero(left>=right))
    return (extreme+1)/(n+1)

def holm(rows):
    ordered=sorted(rows,key=lambda r:r["p"])
    running=0.
    for i,r in enumerate(ordered):
        running=max(running,(len(ordered)-i)*r["p"])
        r["holm8"]=min(1.,running)

def describe(pred,target):
    both=np.minimum(pred,target)
    first=(both>0).sum()
    tp=both.sum()
    empty=(target.sum(axis=1)==0)
    positives=(pred.sum(axis=1)>0)
    return dict(**scores(pred,target),first_tp=int(first),first_fp=int((pred>0).sum()-first),
                extra_tp=int(tp-first),extra_fp=int(pred.sum()-(pred>0).sum()-tp+first),
                pred_total=int(pred.sum()),empty_triggered=int((empty&positives).sum()),
                precision=float(tp/max(1,pred.sum())),recall=float(tp/max(1,target.sum())))

def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def evaluate(bundles,rawtrain,rawtest,out):
    rows,masks=cohorts(rawtrain,rawtest)
    assert len(rows)==850 and sum(masks["opinion_only"])==677
    blinded=[Row("",r.text,None,True) for r in rows]
    metrics=[]
    contrasts=[]
    boot_rng=np.random.default_rng(SEED)
    swap_rng=np.random.default_rng(SEED+1)
    for task,bundle in bundles.items():
        outputs=infer(blinded,bundle)
        for name,mask in masks.items():
            current=[r for r,keep in zip(rows,mask) if keep]
            ids=np.unique([r.review for r in current],return_inverse=True)[1]
            truth=gold(current,task)
            totals={}
            for method in METHODS:
                values=outputs[method][mask]
                metrics.append(dict(task=task,cohort=name,method=method,**summary(current),**describe(values,truth)))
                totals[method]=grouped(values,truth,ids)
            dist=resample(totals,boot_rng)
            for first,second in CONTRASTS:
                a,b=totals[first],totals[second]
                diff=rate(a.sum(axis=0))-rate(b.sum(axis=0))
                lo,hi=np.quantile(dist[first]-dist[second],[.025,.975])
                p=swap_p(a,b,swap_rng) if name=="all" else ""
                changed=int((outputs[first][mask]!=outputs[second][mask]).any(axis=1).sum())
                contrasts.append(dict(task=task,cohort=name,first=first,second=second,changed_sentences=changed,
                                     delta_pp=diff,low_pp=lo,high_pp=hi,p=p,holm8=""))
    family=[r for r in contrasts if r["cohort"]=="all"]
    assert len(family)==8
    holm(family)
    write_csv(out/"metrics.csv",metrics)
    write_csv(out/"contrasts.csv",contrasts)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["freeze","score"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    lock=args.out/"freeze.json"
    files=("PLAN.md","spanish.py","sources.py","requirements.txt")
    digests={path:hashlib.sha256((FOLDER/path).read_bytes()).hexdigest() for path in files}
    training=load(args.folder,"train")
    bundles,record=train_model(training)
    record["software"]=digests
    if args.phase=="freeze":
        with lock.open("x",encoding="utf-8") as f:
            json.dump(record,f,indent=2,sort_keys=True)
        print("Training-only decisions recorded. Test file unopened by this phase.")
        return
    if json.loads(lock.read_text())!=record:
        raise ValueError("Training-only receipt does not match. Check versions, code and inputs.")
    heldout=load(args.folder,"test")
    assert not ({r.review for r in training}&{r.review for r in heldout})
    evaluate(bundles,training,heldout,args.out)
    print("Verified training receipt. Aggregate evaluation complete.")

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
