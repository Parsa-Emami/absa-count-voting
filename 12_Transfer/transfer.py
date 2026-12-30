"""Frozen seven-panel comparison. No network requests. All outputs are aggregate."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
from collections import Counter
import argparse,csv,json,hashlib,re,unicodedata,math
import numpy as np
HERE=Path(__file__).resolve().parent
PANELS=['cs','es','fr','nl','ru','inclusion','transport']
SEEDS=[5,10,15,20,25]
TASKS=['acd','acsa','tasd']
NBOOT=10000
NSWAP=100000
def check(ok,msg):
    if not ok:raise ValueError(msg)
def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def textkey(text):
    x=unicodedata.normalize('NFKC',text)
    return unicodedata.normalize('NFKC',''.join(c for c in x if unicodedata.category(c)!='Cf'))
def clean(s):return s.strip().strip("'\"").strip().casefold()
def extract(x,source,target):
    check(target!='acsa' or source!='acd','No ACD to ACSA conversion')
    if isinstance(x,dict):x=x['predictions']
    check(isinstance(x,list),'Invalid record')
    arity={'acd':1,'acsa':2,'tasd':3}[source]
    result=[]
    for item in x:
        if isinstance(item,str):item=item.split(':',arity-1)
        check(isinstance(item,list) and len(item)==arity and all(isinstance(y,str) for y in item),'Unexpected emitted tuple')
        result.append((clean(item[0]),) if target=='acd' else (clean(item[0]),clean(item[1])))
    return Counter(result)
def combine(streams,upper=True):
    n=len(streams);k=n//2 if upper else (n-1)//2
    check(all(len(s)==len(streams[0]) for s in streams),'Mismatched stream length')
    out=[]
    for rows in zip(*streams):
        counts=Counter()
        for key in set().union(*rows):
            c=sorted(min(7,row[key]) for row in rows)[k]
            if c:counts[key]=c
        out.append(counts)
    return out
def measures(a,b):
    return np.asarray([[2*len(p.keys()&g.keys()),len(p)+len(g),2*(p&g).total(),p.total()+g.total()] for p,g in zip(a,b)],dtype=float)
def f1(z):
    return np.divide(z[...,0],z[...,1],out=np.zeros_like(z[...,1],dtype=float),where=z[...,1]>0)
def holm(p):
    order=np.argsort(p,kind='stable')
    adj=np.zeros(len(p))
    adj[order]=np.minimum(1.,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return adj
def test(blocks,pos,B=NBOOT,P=NSWAP):
    # axes are cluster, seed, system (direct then vote), statistic (twice TP then total)
    groups,seeds=blocks.shape[:2]
    def delta(x):return (f1(x[...,1,:])-f1(x[...,0,:])).mean(axis=-1)
    totals=blocks.sum(axis=0);obs=float(delta(totals))
    rng=np.random.default_rng([20261230,pos,0])
    boots=[]
    for i in range(0,B,256):
        n=min(B-i,256)
        idx=rng.integers(0,groups,size=(n,groups))
        w=np.stack([np.bincount(r,minlength=groups) for r in idx]).astype(float)
        sampled=(w@blocks.reshape(groups,-1)).reshape(n,seeds,2,2)
        boots.extend(delta(sampled))
    ci=np.quantile(boots,[.025,.975])
    diff=(blocks[:,:,1]-blocks[:,:,0]).reshape(groups,-1)
    diff=diff[np.any(diff!=0,axis=1)]
    rng=np.random.default_rng([20261230,pos,1]);extreme=0
    for i in range(0,P,512):
        n=min(P-i,512)
        swap=rng.integers(0,2,size=(n,len(diff)),dtype=np.int8)
        move=(swap.astype(float)@diff).reshape(n,seeds,2)
        d=(f1(totals[:,1]-move)-f1(totals[:,0]+move)).mean(axis=1)
        extreme+=int((np.abs(d)>=abs(obs)-1e-14).sum())
    return dict(gain_pp=100*obs,lo_pp=100*ci[0],hi_pp=100*ci[1],active_clusters=len(diff),
                extreme=extreme,swaps=P,p=(extreme+1)/(P+1))
def load_inputs(root):
    paths={}
    for r in read(HERE/'inputs.csv'):
        path=(root/r['local_path']).resolve()
        check(path.is_relative_to(root),'Path must be in input root')
        check(hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'],r['local_path'])
        if path.name=='test.json':key=(path.parent.name,'input',0)
        else:
            parts=path.parent.name.split('_');key=(parts[1],parts[0],int(parts[-1]))
        check(key not in paths,'Duplicate file');paths[key]=path
    check(len(paths)==112,'Incomplete inputs')
    return paths
def panel(ds,pos,paths):
    raw=[json.loads(s) for s in paths[ds,'input',0].read_text(encoding='utf-8').splitlines()]
    n=len(raw);review=ds in ['es','fr','nl','ru']
    if review:
        check(all(re.fullmatch(r'.+:[0-9]+',r['id']) for r in raw),'Missing review ID')
    keys=[r['id'].rsplit(':',1)[0] if review else textkey(r['text']) for r in raw]
    names={};gid=np.array([names.setdefault(x,len(names)) for x in keys])
    gold={task:[extract(r['labels'],'tasd',task) for r in raw] for task in ['acd','acsa']}
    sources={};diagnostics=[]
    for seed in SEEDS:
        for task in TASKS:
            doc=json.loads(paths[ds,task,seed].read_text(encoding='utf-8'))['test']
            check(len(doc)==n,'Source length mismatch')
            for output in (['acd'] if task=='acd' else ['acd','acsa']):
                check([extract(r['gold_labels'],task,output) for r in doc]==gold[output],'Gold projection mismatch')
                pred=[extract(r['predictions'],task,output) for r in doc]
                sources[seed,task,output]=pred
                diagnostics.append(dict(panel=ds,seed=seed,source=task,output=output,rows=n,
                    empty=sum(not r for r in pred),repeated_prediction_rows=sum(r.total()>len(r) for r in pred),
                    repeated_gold_rows=sum(r.total()>len(r) for r in gold[output]),gold_alignment=True))
    blocks=np.zeros((len(names),len(SEEDS),2,2));scores=[]
    for j,seed in enumerate(SEEDS):
        acd=[sources[seed,t,'acd'] for t in ['acsa','acd','tasd']]
        acsa=[sources[seed,t,'acsa'] for t in ['acsa','tasd']]
        same=[sources[SEEDS[(j+k)%len(SEEDS)],'acd','acd'] for k in range(3)]
        tests={'acd':{'from_acsa':acd[0],'direct':acd[1],'from_tasd':acd[2],'vote3':combine(acd),'same3':combine(same)},
           'acsa':{'direct':acsa[0],'from_tasd':acsa[1],'upper2':combine(acsa),'lower2':combine(acsa,False)}}
        for target,systems in tests.items():
            for method,pred in systems.items():
                stats=measures(pred,gold[target]);z=stats.sum(axis=0)
                if target=='acd' and method in ['direct','vote3']:
                    np.add.at(blocks[:,j,int(method=='vote3')],gid,stats[:,:2])
                scores.append(dict(panel=ds,seed=seed,target=target,method=method,n=n,
                    set_f1=float(f1(z[:2])),multiset_f1=float(f1(z[2:])),
                    set_2tp=int(z[0]),set_den=int(z[1]),multi_2tp=int(z[2]),multi_den=int(z[3])))
    summary=dict(panel=ds,items=n,clusters=len(names),unit='review' if review else 'canonical_text',seeds=len(SEEDS))
    for kind in ['direct','vote3','same3']:
        summary[kind]=np.mean([r['set_f1'] for r in scores if r['target']=='acd' and r['method']==kind])
    summary.update(test(blocks,pos));summary['vote_minus_same_pp']=100*(summary['vote3']-summary['same3'])
    check(abs(summary['gain_pp']-100*(summary['vote3']-summary['direct']))<1e-10,'Averaging mismatch')
    return scores,summary,diagnostics
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args();paths=load_inputs(args.inputs.resolve())
    args.out.mkdir(exist_ok=False,parents=True)
    scores=[];primary=[];audit=[];averages=[]
    for i,ds in enumerate(PANELS):
        x,y,z=panel(ds,i,paths);scores.extend(x);primary.append(y);audit.extend(z)
        print('Completed',ds,flush=True)
    for row,p in zip(primary,holm([r['p'] for r in primary])):
        row['p_holm7']=p
        row['mc_se']=math.sqrt(row['p']*(1-row['p'])/(row['swaps']+1))
    for ds in PANELS:
        for t,m in sorted(set((r['target'],r['method']) for r in scores)):
            sub=[r for r in scores if (r['panel'],r['target'],r['method'])==(ds,t,m)]
            check(len(sub)==5,'Incomplete seed panel')
            averages.append(dict(panel=ds,target=t,method=m,set_f1=np.mean([r['set_f1'] for r in sub]),
                       multiset_f1=np.mean([r['multiset_f1'] for r in sub])))
    save(args.out/'primary.csv',primary);save(args.out/'seed_scores.csv',scores)
    save(args.out/'five_seed_means.csv',averages);save(args.out/'alignment.csv',audit)
    print('Done.',len(scores),'aggregate rows,',len(primary),'primary contrasts.')
if __name__=='__main__':main()
