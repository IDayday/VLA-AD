"""Plot paired advantages for the same fixed geometry families on each population."""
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


def read(p):return json.loads(p.read_text())


def main():
    dev=read(ROOT/'evidence/spatial_vlm/spatial_vlm-full-native-paired.json')['versions']
    conf=read(ROOT/'results/spatial-confirmation-v1/summary.json')['versions']
    reports=ROOT/'results/official-first-release-v1'
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(8.3,3.4),sharey=True)
    raw={}
    for ax,(v,title) in zip(axes,[('v1.1','PDMS'),('v2.2','Single-stage ePDMS')],strict=True):
        final=read(reports/f'TEST-{v}.json')
        for other,color,symbol,shift in [('command','#a7642d','s',-.095),('global','#236958','o',.095)]:
            vals=[dev[v]['comparisons'][other]['metrics']['score'],conf[v]['paired'][f'singles/projected-{other}']['score'],
                  final['paired_comparisons']['spatial-projected__spatial-'+other]['score']]
            raw[v+'-'+other]=[{k:x[k] for k in ('difference','ci95')} for x in vals]
            for i,x in enumerate(vals):
                point=100*x['difference'];lo,hi=100*np.array(x['ci95'])
                ax.errorbar(point,2-i+shift,xerr=[[point-lo],[hi-point]],fmt=symbol,color=color,capsize=3,ms=5,lw=1.5)
        ax.axvline(0,color='#81918e',ls='--',lw=.95);ax.set_axisbelow(True);ax.grid(axis='x',color='#dde5e2',lw=.65)
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.set(title=title,xlabel='Paired score difference (points)',ylim=(-.4,2.45));ax.set_xlim(-.9,2.05)
        ax.set_yticks([2,1,0],['Development (6)','Confirmation (26)','NAVTEST (44)'])
    handles=[plt.Line2D([],[],color=c,marker=m,lw=1.4,label=l) for c,m,l in [('#a7642d','s','Executed minus commanded'),('#236958','o','Executed minus global')]]
    fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.55,.0))
    fig.subplots_adjust(left=.20,right=.99,top=.88,bottom=.25,wspace=.12)
    p=ROOT/'results/figures'
    for ext in ('svg','pdf'):fig.savefig(p/f'geometry-generalization.{ext}',bbox_inches='tight')
    (p/'geometry-generalization.json').write_text(json.dumps(raw,indent=2)+'\n');plt.close(fig)


if __name__=='__main__':main()
