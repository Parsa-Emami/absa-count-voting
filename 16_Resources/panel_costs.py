"""Reproduce paired timing budgets without original messages, checkpoints or predictions."""
from pathlib import Path
from statistics import median,mean
import argparse,csv,math
P=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def panel_costs(runs,scores):
    out=[];lookup={(r['panel'],r['task'],int(r['seed'])):r for r in runs}
    keys=[5,10,15,20,25];methods=['acd','acsa','tasd']
    assert len(lookup)==len(runs)==105
    for r in scores:
        panel=r['panel']
        for field in ('train_seconds','generation_loop_seconds'):
            if not lookup[panel,'acd',5][field]:continue
            def get(t,k):
                z=lookup[panel,t,k];assert int(z['records'])==int(r['items'])
                x=float(z[field]);assert math.isfinite(x) and x>0
                return x
            single=[get('acd',k) for k in keys]
            same=[sum(single[(i+n)%5] for n in range(3)) for i in range(5)]
            mixed=[sum(get(t,k) for t in methods) for k in keys]
            assert math.isclose(sum(same),3*sum(single))
            out.append(dict(panel=panel,model=lookup[panel,'acd',5]['model'],timer=field,
                single_mean_h=mean(single)/3600,same3_mean_h=mean(same)/3600,mixed_mean_h=mean(mixed)/3600,
                mixed_to_single=sum(mixed)/sum(single),mixed_to_same3=sum(mixed)/sum(same),
                min_ratio_to_same3=min(a/b for a,b in zip(mixed,same)),max_ratio_to_same3=max(a/b for a,b in zip(mixed,same)),
                mixed_minus_single_F1_pp=r['gain_pp'],mixed_minus_same3_F1_pp=r['vote_minus_same_pp']))
    assert len(out)==9
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    results=panel_costs(rows(P/'results/archived_runs.csv'),rows(P.parent/'12_Transfer/outputs/primary.csv'))
    with a.output.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
