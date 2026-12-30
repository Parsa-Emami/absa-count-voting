"""Descriptive MAMS-ACSA control. Uses the adjacent Spanish CPU implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from fetch import read, DIGESTS
from overlap import key
HERE=Path(__file__).resolve().parent
SHARED=HERE.parent/"13_Spanish"
sys.path.insert(0,str(SHARED))
import spanish as core
from spanish import np, threadpool_limits

# Only the two available encodings enter the MAMS analysis.
CATS=("ambience","food","menu","miscellaneous","place","price","service","staff")
POLS=("negative","neutral","positive")
CONTRASTS=[("selected","word"),("selected","single"),("selected","uniform"),
           ("selected","weighted"),("uniform","word"),("uniform","single")]

def configure():
    core.WIDTH={"acd":len(CATS),"acsa":len(CATS)*len(POLS)}
    core.ENCODINGS=("acd","acsa")

def load(folder,split,forbidden):
    mask=json.loads((HERE/"overlap.json").read_text())[split]
    omitted=set(mask["exclude_prior_0based"])
    rows=[]
    rawkeys=set()
    duplicated=0
    xml=read(folder,split)
    for i,sentence in enumerate(xml.findall("sentence")):
        text=sentence.findtext("text")
        k=key(text)
        rawkeys.add(k)
        y=np.zeros((len(CATS),len(POLS)),dtype=int)
        for label in sentence.findall("./aspectCategories/aspectCategory"):
            c=CATS.index(label.attrib["category"])
            p=POLS.index(label.attrib["polarity"])
            y[c,p]+=1
        duplicated+=int(np.maximum(0,y.sum(axis=1)-1).sum())
        if i in omitted or not k or k in forbidden:
            continue
        rows.append(core.Row(k,text,y.ravel(),True))
    assert duplicated==0 and len(rawkeys)==mask["unique"]
    assert len(rows)==mask["total"]-len(omitted)
    return rows,rawkeys

def info(rows):
    info=core.summary(rows)
    info["keys"]=info.pop("reviews")
    labels=core.gold(rows,"acd")
    info["extra_gold"]=int(np.maximum(0,labels-1).sum())
    info["min_labels"]=int(labels.sum(axis=1).min())
    info["max_labels"]=int(labels.sum(axis=1).max())
    return info

def blocks(rows,cut):
    parts=[[],[]]
    for r in rows:
        token=str(core.SEED)+"\0"+r.review
        h=int(hashlib.sha256(token.encode()).hexdigest()[:16],16)%5
        parts[int(h>=cut)].append(r)
    return parts

def train_model(folder):
    training,tkeys=load(folder,"train",set())
    development,dkeys=load(folder,"val",tkeys)
    train,cal=blocks(training,4)
    fit,choose=blocks(development,3)
    vec,features,banks,cal_pred=core.train_experts(train,cal)
    reliability,names=core.measure_reliability(cal_pred,"acd",cal)
    shared=("acd",train,vec,features,banks)
    correction=core.Correction(core.make_inputs(fit,*shared),core.gold(fit,"acd"))
    batch=core.make_inputs(choose,*shared)
    w,trials=core.choose_weight(batch[1],correction.predict(batch),core.gold(choose,"acd"))
    receipt={
        "inputs":DIGESTS,"training":info(training),"validation":info(development),
        "partitions":dict(zip(("train","cal","fit","choose"),map(info,[train,cal,fit,choose]))),
        "views":names,"reliability":reliability.tolist(),"selected_single":names[np.argmax(reliability)],
        "thresholds":[b.threshold for b in banks.values()],"weight":w,"trials":trials,
        "sha256":{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                  for f in ("mams.py","PLAN.md","fetch.py","overlap.py","overlap.json",
                            "../13_Spanish/spanish.py","../13_Spanish/sources.py","../13_Spanish/requirements.txt")}}
    return (shared,correction,reliability,w),receipt,tkeys|dkeys

def predict(rows,bundle):
    shared,correction,rel,w=bundle
    hidden=[core.Row("",r.text,None,True) for r in rows]
    prepared=core.make_inputs(hidden,*shared)
    tensor,vote,_=prepared
    weighted=np.average(tensor[:,:,None,:]>=core.LEVELS[:,None],axis=-1,weights=rel)
    return {"word":tensor[:,:,0],"single":tensor[:,:,np.argmax(rel)],"uniform":(vote>=.5).sum(axis=2),
            "weighted":(weighted>=.5).sum(axis=2),"selected":core.decode(vote,correction.predict(prepared),w)}

def evaluate(rows,outputs,out):
    y=core.gold(rows,"acd")
    ids=np.unique([r.review for r in rows],return_inverse=True)[1]
    metrics=[]
    for method,pred in outputs.items():
        m=core.describe(pred,y)
        assert m["extra_tp"]==0
        metrics.append(dict(method=method,**info(rows),**m,
                            sentences_with_extras=int((pred>1).any(axis=1).sum()),
                            presence_minus_multi_pp=100*(m["presence"]-m["multi"])))
    changes=[]
    for measure in ("presence","multi"):
        f=(lambda v:(v>0).astype(np.int64)) if measure=="presence" else (lambda v:v)
        tables={name:core.grouped(f(pred),f(y),ids) for name,pred in outputs.items()}
        samples=core.resample(tables,np.random.default_rng(core.SEED))
        for a,b in CONTRASTS:
            before=core.rate(tables[b].sum(axis=0))
            after=core.rate(tables[a].sum(axis=0))
            lo,hi=np.quantile(samples[a]-samples[b],[.025,.975])
            changed=(f(outputs[a])!=f(outputs[b])).any(axis=1).sum()
            changes.append(dict(measure=measure,first=a,second=b,delta_pp=after-before,
                                low_pp=lo,high_pp=hi,changed_sentences=int(changed)))
    core.write_csv(out/"metrics.csv",metrics)
    core.write_csv(out/"contrasts.csv",changes)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","score"))
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    configure()
    bundle,receipt,forbidden=train_model(a.folder)
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/"freeze.json"
    if a.phase=="freeze":
        with path.open("x",encoding="utf-8") as stream:
            json.dump(receipt,stream,indent=2,sort_keys=True)
        print("Saved training and validation receipt before test scoring")
        return
    if json.loads(path.read_text())!=receipt:
        raise ValueError("Receipt mismatch")
    test,_=load(a.folder,"test",forbidden)
    assert len(test)==396
    evaluate(test,predict(test,bundle),a.out)
    print("Verified development choices and scored the MAMS control")

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
