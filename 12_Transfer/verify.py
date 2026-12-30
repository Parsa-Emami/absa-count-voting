"""Independent row-wise counting, source emptiness and score checks for the transfer supplement."""
from pathlib import Path
import csv,argparse,json,statistics,hashlib
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def ensure(condition,item):
    if not condition:raise ValueError(item)
def parse(record,arity):
    values=record['predictions'] if isinstance(record,dict) else record
    output=[]
    for e in values:
        if isinstance(e,str):e=e.split(':',arity-1)
        ensure(len(e)==arity,'Bad arity')
        output.append(tuple(field.strip().strip(chr(34)+chr(39)).strip().casefold() for field in e[:2]))
    return output
def vote(streams,at_least):
    # Binary count events with at least k supporting views.
    votes=Counter()
    for labels in streams:
        for label,n in Counter(labels).items():
            for level in range(1,min(7,n)+1):votes[label,level]+=1
    return [label for (label,level),num in votes.items() if num>=at_least]
def counts(pred,gold):
    p=set(pred);g=set(gold)
    hits=0;left=list(gold)
    for key in pred:
        if key in left:
            hits+=1
            left.remove(key)
    return 2*len(p&g),len(p)+len(g),2*hits,len(pred)+len(gold)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path);p.add_argument('scores',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args()
    files={}
    for r in read(HERE/'inputs.csv'):
        path=args.inputs/r['local_path']
        ensure(hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'],path)
        if path.name=='test.json':files[path.parent.name,'input',0]=path
        else:
            task,ds,*_,seed=path.parent.name.split('_')
            files[ds,task,int(seed)]=path
    ref={(r['panel'],int(r['seed']),r['target'],r['method']):r for r in read(args.scores/'seed_scores.csv')}
    summary=read(args.scores/'primary.csv')
    extras=[];checked=0
    for record in summary:
        ds=record['panel'];raw=[json.loads(line) for line in files[ds,'input',0].read_text(encoding='utf-8').splitlines()]
        n=len(raw);seeds=[5,10,15,20,25]
        ensure(n==int(record['items']),'Count changed')
        streams={};empty=Counter();zero=Counter();blank=Counter();raw_available=Counter()
        for seed in seeds:
            for j,task in enumerate(['acd','acsa','tasd'],1):
                values=[r['predictions'] for r in json.loads(files[ds,task,seed].read_text(encoding='utf-8'))['test']]
                ensure(len(values)==n,ds)
                parsed=[parse(item,j) for item in values]
                streams[task,seed]=parsed
                empty[task,seed]=sum(not v for v in parsed)
                for item,labels in zip(values,parsed):
                    if isinstance(item,dict) and not labels and 'output' in item:
                        raw_available[task,seed]+=1
                        zero[task,seed]+=str(item['output']).strip()=='0'
                        blank[task,seed]+=not str(item['output']).strip()
        effects=[];empty_majority=[];abstain=[];empty_direct=[];consensus_gap=[]
        for j,seed in enumerate(seeds):
            sums=defaultdict(lambda:[0]*4);no_prediction=0;two_empty=0;mono_empty=0
            for i,r in enumerate(raw):
                direct=streams['acd',seed][i];pairs=streams['acsa',seed][i];triples=streams['tasd',seed][i]
                projection=lambda seq:[(q[0],) for q in seq]
                ac=[direct,projection(pairs),projection(triples)]
                vc=vote(ac,2)
                no_prediction+=not vc
                two_empty+=sum(not z for z in ac)>=2
                mono_empty+=not direct
                same=[streams['acd',seeds[(j+k)%5]][i] for k in range(3)]
                systems={'acd':dict(direct=direct,from_acsa=ac[1],from_tasd=ac[2],vote3=vc,same3=vote(same,2)),
                         'acsa':dict(direct=pairs,from_tasd=triples,upper2=vote([pairs,triples],1),lower2=vote([pairs,triples],2))}
                gold=parse(r['labels'],3)
                for kind in systems:
                    for method,pp in systems[kind].items():
                        zz=counts(pp,projection(gold) if kind=='acd' else gold)
                        for l,value in enumerate(zz):sums[kind,method][l]+=value
            for (kind,method),z in sums.items():
                a=ref[ds,seed,kind,method]
                ensure(z==[int(a[k]) for k in ('set_2tp','set_den','multi_2tp','multi_den')],(ds,seed,kind,method))
                ensure(float(a['set_f1'])==z[0]/z[1] and float(a['multiset_f1'])==z[2]/z[3],'F1 mismatch')
                checked+=1
            def get(name):
                z=sums['acd',name];return z[0]/z[1]
            effects.append(100*(get('vote3')-get('direct')))
            consensus_gap.append(100*(get('vote3')-get('same3')))
            empty_majority.append(no_prediction);abstain.append(two_empty);empty_direct.append(mono_empty)
        ensure(abs(statistics.mean(effects)-float(record['gain_pp']))<1e-10,ds)
        ensure(abs(statistics.mean(consensus_gap)-float(record['vote_minus_same_pp']))<1e-10,ds)
        ensure((int(record['extreme'])+1)/(int(record['swaps'])+1)==float(record['p']),ds)
        extras.append(dict(panel=ds,n=n,runs=5,positive_seeds=sum(v>0 for v in effects),min_gain_pp=min(effects),
                  max_gain_pp=max(effects),seed_sd_pp=statistics.stdev(effects),min_empty_source_pct=100*min(empty.values())/n,
                  max_empty_source_pct=100*max(empty.values())/n,avg_empty_direct_pct=100*statistics.mean(empty_direct)/n,
                  avg_empty_vote_pct=100*statistics.mean(empty_majority)/n,avg_two_empty_inputs_pct=100*statistics.mean(abstain)/n,
                  empty_source_records=sum(empty.values()),empty_with_raw_text_field=sum(raw_available.values()),
                  raw_zero_when_empty=sum(zero.values()),raw_blank_when_empty=sum(blank.values())))
    adjusted=0.
    for j,r in enumerate(sorted(summary,key=lambda r:float(r['p']))):
        adjusted=max(adjusted,min(1.,float(r['p'])*(len(summary)-j)))
        ensure(abs(adjusted-float(r['p_holm7']))<1e-12,'Adjustment mismatch')
    ensure(checked==315 and len(extras)==7,'Unexpected score matrix')
    with args.out.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(extras[0]));w.writeheader();w.writerows(extras)
    print('Independent replay passed. All 315 set and multiset pairs, seven point differences and Holm adjustments agree.')
if __name__=='__main__':main()
