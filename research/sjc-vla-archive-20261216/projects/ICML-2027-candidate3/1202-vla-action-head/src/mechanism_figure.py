"""Render the independently tabulated training mechanism and a reproducible vocabulary example."""
from pathlib import Path
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
sys.path.append('/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from action_cells import signature
from tracking_geometry import TrackingLookup,load_vocabulary,COARSE_STEPS
from pack_labels import atomic_json


def main():
    evidence=ROOT/'evidence/native/neighbors-train-256';out=ROOT/'results/figures';out.mkdir(parents=True,exist_ok=True)
    with np.load(evidence/'scene-data.npz') as z:
        err=z['errors'];names=z['metric_names'].tolist();se=z['session'];arms=z['arms'].tolist()
        v=err[:,:,:,:,names.index('historical_weighted_surrogate')].mean((2,3))
    rng=np.random.default_rng(12022026);sessions,index=np.unique(se,return_inverse=True)
    sums=np.stack([v[index==i].sum(0) for i in range(len(sessions))]);counts=np.bincount(index)
    samples=rng.integers(len(sessions),size=(4000,len(sessions)))
    vals=sums[samples].sum(1)/counts[samples].sum(1)[:,None];means=v.mean(0);c=np.quantile(vals,[.025,.975],axis=0)
    order=[arms.index(a) for a in ['command','shuffled_longitudinal','executed']]
    colors=['#8a969b','#db9362','#29796d'];fig,ax=plt.subplots(figsize=(5.6,2.8),layout='constrained')
    for i,j in enumerate(order):
        ax.barh(i,means[j],color=colors[i],height=.52);ax.errorbar(means[j],i,xerr=[[means[j]-c[0,j]],[c[1,j]-means[j]]],fmt='none',ecolor='#263e44',capsize=3,lw=1.1)
    ax.set_yticks(range(3),['Command','Tracked, permuted state','Tracked, actual state']);ax.invert_yaxis();ax.set_xlabel('Mean absolute label difference');ax.set_xlim(0,.067)
    ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    for ext in ['svg','pdf']:fig.savefig(out/f'neighbors.{ext}')
    plt.close(fig)
    tracker=TrackingLookup(ROOT/'cache/tracking-native-v22');ids=np.arange(8192);speeds=(.4,10.)
    paths=[tracker.query(speed,0.,ids,steps=COARSE_STEPS) for speed in speeds]
    coord=[signature(x) for x in paths];nearest=[cKDTree(x).query(x,k=2)[1][:,1] for x in coord]
    candidates=[]
    for a in range(len(ids)):
        b=int(nearest[0][a]);d=int(nearest[1][a]);
        if len({a,b,d})<3:continue
        ds=[np.sqrt(((x[a]-x[j])**2).sum()/8) for x in coord for j in (b,d)]
        if min(ds[1]-ds[0],ds[2]-ds[3])>.10:
            candidates.append((min(ds[1]-ds[0],ds[2]-ds[3]),a,b,d,ds))
    if not candidates:raise ValueError('No contrasting pair of neighborhoods')
    contrast,a,b,d,ds=sorted(candidates)[len(candidates)//2];selected=[a,b,d];vocab=load_vocabulary()
    fig,axes=plt.subplots(1,3,figsize=(9,2.65),layout='constrained');labels=['Query','Low-speed neighbor','High-speed neighbor'];cc=['#243f49','#29796d','#c87645']
    for ax,p,title in zip(axes,[vocab[:,COARSE_STEPS],*paths],['Commands','Execution at 0.4 m/s','Execution at 10 m/s']):
        for j,token in enumerate(selected):
            xy=np.vstack((np.zeros((1,2)),p[token,:,:2]));ax.plot(xy[:,0],xy[:,1],['-','--',':'][j],c=cc[j],marker=['o','x','+'][j],ms=3,lw=1.5,label=labels[j]);
        ax.set_title(title,fontsize=10);ax.set_xlabel('Forward (m)');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Lateral (m)');axes[0].legend(frameon=False,fontsize=7)
    # Shared axes keep changes of scale from exaggerating the effect.
    xl=[q.get_xlim() for q in axes];yl=[q.get_ylim() for q in axes]
    for q in axes:q.set_xlim(min(x[0] for x in xl),max(x[1] for x in xl));q.set_ylim(min(x[0] for x in yl),max(x[1] for x in yl))
    for ext in ['svg','pdf']:fig.savefig(out/f'command-execution.{ext}')
    plt.close(fig)
    atomic_json(out/'figure-data.json',{'order':['command','shuffled_longitudinal','executed'],'means':means[order].tolist(),
                'intervals':c[:,order].tolist(),'bootstrap':'4000 source-session replicates, ratio of scene-level sums',
                'example':{'speeds':speeds,'action_ids':selected,'distance_comparisons':ds,'qualifying_count':len(candidates),'contrast':float(contrast),
                           'selection':'Median maximin nearest-neighbor switch among positive switches above 0.10 footprint units; no scene labels used'}})

if __name__=='__main__':main()
