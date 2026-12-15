"""Render matched NAVTEST model scores with the actual range across the three fixed seeds."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from checkpoint import TASK,read
cache=TASK/'work/figure-cache';cache.mkdir(exist_ok=True);os.environ['MPLCONFIGDIR']=str(cache)
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/work/hugsim/runtime/deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def main():
    root=TASK/'records';results=sorted(root.glob('v*/fulltest/comparison.json'),key=lambda f:read(f.parent/'FREEZE.json')['utc'])
    if not results:return
    source=TASK.parent/'1126-navsim-adaptation/work/full'
    labels=['Original','v000 wide']+[p.parent.parent.name.split('-')[0] for p in results]
    colors=['#8b9692','#70887d']+['#286554']*(len(results)-1)+['#104c71']
    fig,axes=plt.subplots(1,2,figsize=(9.4,1.1+len(labels)*.62),sharey=True,layout='constrained')
    low=65;high=92
    for metric,ax in enumerate(axes,1):
        data=pd.read_csv(source/f'v{metric}-paired.csv',usecols=['seed','old','new'])
        group=data.groupby('seed')[['old','new']].mean()*100
        rows=[group.old.to_numpy(),group.new.to_numpy()]+[np.array([b['calibrated'] for b in read(f)['metrics'][str(metric)]['by_seed'].values()]) for f in results]
        ax.axvline(85,color='#777',linestyle='--',lw=1,alpha=.8)
        for i,arr in enumerate(rows):
            assert arr.shape==(3,); y=len(labels)-1-i;c=colors[i]
            ax.hlines(y,arr.min(),arr.max(),color=c,lw=4,alpha=.65)
            ax.plot(arr.mean(),y,'o',color=c,ms=6)
            ax.text(arr.max()+.45,y,f'{arr.mean():.2f}',va='center',fontsize=9,color=c)
        ax.set_title(['NAVSIM v1.1 PDMS','NAVSIM v2.2 ePDMS'][metric-1],loc='left',fontweight='bold',fontsize=12,color='#193a33')
        ax.set_xlim(low,high);ax.set_xticks([65,70,75,80,85,90]);ax.set_ylim(-.6,len(labels)-.35)
        ax.set_yticks(np.arange(len(labels)),labels[::-1]);ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.12);ax.set_xlabel('Score / 100')
    dest=TASK.parent/'doc/work-output'/TASK.name/'full-scores.svg';fig.savefig(dest,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
