"""Render the paired projection effects at each completed TRAIN scale."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
sys.path.append('/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    scales=[('4k','4,000'),('20k','20,000'),('full','85,813')]
    modes=[('global','Global sampling','o','#176958',.15),('mirrored','Mirrored path','s','#ad5b31',0.),
           ('command','Commanded path','^','#2b5790',-.15)]
    data={slug:json.loads((ROOT/'evidence/spatial_vlm'/f'spatial_vlm-{slug}-native-paired.json').read_text()) for slug,_ in scales}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.85),sharey=True)
    for ax,(version,label) in zip(axes,[('v1.1','PDMS'),('v2.2','Single-stage ePDMS')],strict=True):
        ax.axvline(0,color='#6b7c75',lw=1,ls='--');ax.grid(axis='x',color='#e0e8e3',lw=.7);ax.set_axisbelow(True)
        for j,(scale,_) in enumerate(scales):
            values=data[scale]['versions'][version]['comparisons']
            for ctrl,name,marker,color,offset in modes:
                if ctrl not in values:continue
                v=values[ctrl]['metrics']['score'];pt=100*v['difference'];lo,hi=100*np.array(v['ci95'])
                ax.errorbar(pt,2-j+offset,xerr=[[pt-lo],[hi-pt]],fmt=marker,color=color,capsize=3,ms=5,lw=1.5)
        ax.set(title=label,xlabel='Score difference (points)',xlim=(-.5,3.25),ylim=(-.42,2.48))
        ax.set_yticks([2,1,0],[name for _,name in scales]);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    axes[0].set_ylabel('Training scenes')
    handles=[plt.Line2D([],[],color=color,marker=marker,lw=1.3,label=name) for _,name,marker,color,_ in modes]
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.53,.003))
    fig.subplots_adjust(top=.89,bottom=.23,left=.107,right=.985,wspace=.13)
    out=ROOT/'results/figures';out.mkdir(parents=True,exist_ok=True)
    for ext in ('svg','pdf'):fig.savefig(out/('spatial-projection-gains.'+ext),bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
