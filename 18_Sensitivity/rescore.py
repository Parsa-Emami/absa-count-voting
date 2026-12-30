"""Post hoc MobASA overlap sensitivity using prediction records verified by 12_Transfer."""
from pathlib import Path
import argparse, hashlib, json, sys, unicodedata
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'12_Transfer'))
import transfer as t
import numpy as np

def key(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())

def get(p, sha):
    b=p.read_bytes()
    t.check(hashlib.sha256(b).hexdigest()==sha,'Unrecognized file '+p.name)
    return [json.loads(s) for s in b.decode('utf-8').splitlines()]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['predictions','inclusion','output']:
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    paths=t.load_inputs(a.predictions.resolve())
    train=get(a.inclusion/'train.json','f2efeb8adfdf3a2b081f9876761b73e29394ed7e07f2731d2d073b7cc80d1074')
    dev=get(a.inclusion/'dev.json','eac584c0ede814a67aaa35b2cd7753c073897fd3252c6afd402a5d5585fa5b9b')
    raw=get(paths['inclusion','input',0],'3d89961325df57b187faef457c1be37addead27032de0363d24e6b59457671f4')
    kt,kd,ke=[{key(r['text']) for r in split} for split in (train,dev,raw)]
    t.check(not ({r['text'] for r in train} & {r['text'] for r in raw}), 'Verbatim match')
    t.check('' not in kt|kd|ke and len(ke)==len(raw),'Unexpected empty or repeated test key')
    keep=np.array([key(r['text']) not in kt|kd for r in raw])
    gold=[t.extract(r['labels'],'tasd','acd') for r in raw]
    src={}
    for seed in t.SEEDS:
        for task in t.TASKS:
            rec=json.loads(paths['inclusion',task,seed].read_bytes())['test']
            t.check([t.extract(x['gold_labels'],task,'acd') for x in rec]==gold,'Gold alignment failure')
            src[seed,task]=[t.extract(x['predictions'],task,'acd') for x in rec]
    blocks=np.zeros((len(raw),len(t.SEEDS),3,2))
    for j,seed in enumerate(t.SEEDS):
        mixed=t.combine([src[seed,k] for k in t.TASKS])
        direct3=t.combine([src[t.SEEDS[(j+k)%5],'acd'] for k in range(3)])
        for col,pred in enumerate([src[seed,'acd'],mixed,direct3]):
            blocks[:,j,col]=t.measures(pred,gold)[:,:2]
    base=next(r for r in t.read(t.HERE/'outputs/primary.csv') if r['panel']=='inclusion')
    rows=[]
    for name,arr in [('full',blocks),('screened',blocks[keep])]:
        d=dict(sample=name,items=len(arr),train_matches=len(ke&kt),dev_matches=len(ke&kd))
        scores=t.f1(arr.sum(axis=0))
        for j,m in enumerate(('direct','vote3','same3')):
            d[m]=float(scores[:,j].mean())
            if name=='full':t.check(abs(d[m]-float(base[m]))<1e-12,'Full result mismatch')
        d.update(t.test(arr[:,:,:2,:],t.PANELS.index('inclusion')))
        d['vote_minus_same_pp']=100*(d['vote3']-d['same3'])
        if name=='full':
            for m in ('gain_pp','lo_pp','hi_pp','p','vote_minus_same_pp'):
                t.check(abs(d[m]-float(base[m]))<1e-10,'Original test mismatch')
        rows.append(d)
    t.save(a.output,rows)

if __name__=='__main__':
    main()
