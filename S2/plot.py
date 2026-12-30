"""Paired effect and fixed-budget displays, derived only from CSV estimates."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import sys
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,'axes.edgecolor':'#a9b7bc','text.color':'#142e40','axes.labelcolor':'#142e40','xtick.color':'#34505a','ytick.color':'#142e40'})
D=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else D/'plots'
out.mkdir(exist_ok=True,parents=True)
cases=[('rest-16','acsa'),('GERestaurant','acsa'),('rest-16','acd'),('GERestaurant','acd')]
labels=['English ACSA','German ACSA','English ACD','German ACD']
teal='#00675e';red='#ad491e';blue='#214d7a'
def save(f,num):
    f.savefig(out/f'Figure_{num}.pdf',bbox_inches='tight',pad_inches=.08,metadata={'CreationDate':None})
    f.savefig(out/f'Figure_{num}.png',bbox_inches='tight',pad_inches=.08,dpi=360)
    plt.close(f)
def base(ax):
    ax.grid(True,axis='x',lw=.65,color='#d7dfe1',zorder=0)
    ax.set_yticks([3,2,1,0],labels)
    ax.tick_params(axis='y',length=0,pad=9);ax.tick_params(axis='x',length=3)
    ax.set_ylim(-.48,3.49);ax.set_axisbelow(True)
ci=pd.read_csv(D/'primary_grouped_ci.csv')
r=pd.read_csv(D/'exact176.csv')
f,ax=plt.subplots(figsize=(5.66,2.73));base(ax);ax.axvline(0,lw=1,color='#49515b')
for j,(ds,t) in enumerate(cases):
    for m,dy,c,marker in [('multiset',.125,teal,'o'),('set',-.125,red,'s')]:
        z=ci[(ci.dataset==ds)&(ci.task==t)&(ci.metric==m)&(ci['mode']!='prefix_sensitivity')].iloc[0]
        x=r[(r.dataset==ds)&(r.task==t)&(r.metric==m)&(r.method=='consensus_anchored_hybrid')].iloc[0].gain_pp
        ax.errorbar(x,3-j+dy,xerr=[[x-z.low_pp],[z.high_pp-x]],capsize=2.5,fmt=marker,color=c,mfc=c if m=='multiset' else 'white',mew=1.1,ms=5,lw=1.55,label=('Multiset' if m=='multiset' else 'Presence') if j==0 else None)
ax.set_xlim(-1.65,5.9);ax.set_xlabel('Micro F1 difference from the reference (percentage points)',labelpad=7)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,handlelength=1.5,borderaxespad=0)
save(f,1)
s=pd.read_csv(D/'subsets.csv');f,ax=plt.subplots(figsize=(5.66,2.74));base(ax);ax.axvline(0,lw=1,color='#49515b')
for j,(ds,t) in enumerate(cases):
    k=3 if t=='acsa' else 2
    b=s[(s.dataset==ds)&(s.task==t)&(s.k==k)]
    x=np.sort(b[b.kind=='mixed_target'].multi.values-b[b.kind=='target'].multi.iloc[0])
    y=3-j+np.array([0,.115,-.115,.21,-.21]*4)[:len(x)]
    ax.scatter(x,y,s=22,edgecolors=blue,facecolors='white',linewidths=1,label='Each mixed subset' if j==0 else None,zorder=3)
    ax.scatter(x.mean(),3-j,s=46,marker='D',color=red,label='Mean across subsets' if j==0 else None,zorder=4)
    ax.text(3.12,3-j,f'{x.mean():+.2f}',fontsize=9,color=red,weight='bold',ha='left',va='center')
ax.set_xlabel('Multiset F1 difference from the target-only vote (points)',labelpad=7)
ax.set_xlim(-4.7,4.17);ax.set_xticks(range(-4,4));ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,handlelength=1.1,borderaxespad=0,columnspacing=1.35)
save(f,2)
