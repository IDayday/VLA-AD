"""Plot two actually scored correction trajectories with native intent and the four-second evidence window."""
import os
from pathlib import Path
import numpy as np
from state import DATA,WORK3,read,SEEDS
os.environ.setdefault('MPLCONFIGDIR',str(DATA/'runtime/matplotlib'))
try:
    import matplotlib
except ModuleNotFoundError:
    import sys
    from batch_contract import BASELINE
    sys.path.append(str(BASELINE/'work/hugsim/runtime/deps'))
    import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def speeds(r,initial):
    xy=np.asarray(r['simulated_poses'])[:,:2];return np.r_[initial,np.linalg.norm(np.diff(xy,axis=0),axis=1)*10]
def main():
    examples=[('b6b0d74d78435064','0021','A. Braking behind the stopped SUV','#08775e'),('a59b61a0ebe55cfa','0005','B. Stop requested, acceleration observed','#b45125')]
    fig,axes=plt.subplots(1,2,figsize=(9.7,3.5),layout='constrained')
    time=np.arange(41)/10.
    for ax,(t,n,title,color) in zip(axes,examples):
        base=read(WORK3/'evidence'/t/'ready.json');p=DATA/'jobs'/t/n;new=read(p/'scoring.json');qa=read(DATA/'audit'/t/f'{n}.json');d=read(p/'decision.json')
        v=float(np.linalg.norm(base['ego_velocity'][-1][:2]))
        for label,rows,c,ls in [('Original text',base['trajectories'],'#536277','--'),('Corrected text',new,color,'-')]:
            curves=np.array([speeds(rows[str(s)],v) for s in SEEDS])
            ax.fill_between(time,curves.min(0),curves.max(0),color=c,alpha=.17,linewidth=0)
            ax.plot(time,curves.mean(0),color=c,ls=ls,lw=2.3,label=label)
        ax.set(xlabel='Time in simulation (s)',ylabel='Executed speed (m/s)',xlim=(0,4),ylim=(0,None))
        ax.set_xticks(range(5));ax.grid(axis='y',color='#dce3e9',lw=.7);ax.spines[['top','right']].set_visible(False)
        ax.set_title(title,loc='left',fontsize=11,fontweight='bold')
        ax.text(.03,.72 if n=='0021' else .94,'PDMS '+ ' / '.join(f'{d["scores"][str(s)]["score"]*100:.1f}' for s in SEEDS),transform=ax.transAxes,va='top',fontsize=9)
        ax.legend(loc='lower left' if n=='0021' else 'upper right',frameon=False,fontsize=8,bbox_to_anchor=(0,.0) if n=='0021' else (1,.90))
    fig.savefig(DATA/'execution-window.svg',format='svg',metadata={'Date':None})
    import sys
    if '--preview' in sys.argv:fig.savefig(DATA/'runtime/window-preview.png',dpi=120)
    plt.close(fig)
if __name__=='__main__':main()
