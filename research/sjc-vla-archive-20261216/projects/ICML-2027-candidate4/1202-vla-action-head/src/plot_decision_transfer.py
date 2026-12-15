"""Plot the registered cross-fits and size-matched disclosed-action comparison."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    scores=json.loads((ROOT/'results/heldout-action-full/equal32.json').read_text())
    if scores['scenes']!=2048 or scores['sessions']!=130:
        raise ValueError('Expected full recording coverage for the size-matched contrast')
    methods=[('minimax','Worst comparison','#875535','D'),('return_levels','Return levels','#087c70','o'),
             ('nearest_E_score','Nearest measured score','#436eb6','s')]
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.15),sharey=True)
    for ax,(condition,title) in zip(axes,[('random_id','Random split'),('geometry_block','Geometric split')],strict=True):
        for method,lab,color,mark in methods:
            for version,style in [('v1','-'),('v2','--')]:
                row=scores['methods'][condition+'-'+version][method]
                ax.plot([0,1],[row['seen_points'],row['unseen_points']],color=color,marker=mark,linestyle=style,
                        lw=1.7,ms=4.5,label=lab if version=='v1' else None)
        ax.set_title(title,fontsize=11,fontweight='semibold',loc='left');ax.grid(axis='y',color='#d9dfdf',lw=.55)
        ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False);ax.set_xticks([0,1],['Measured choices','Unseen choices'])
        ax.set_xlim(-.10,1.10);ax.set_ylim(-2.1,51);ax.tick_params(axis='both',labelsize=8,length=0,pad=4)
    axes[0].set_ylabel('Regret on a 32-command menu (points)',fontsize=9)
    axes[1].text(.01,.07,'Solid: v1   Dashed: v2 without EC',transform=axes[1].transAxes,fontsize=8,color='#3e4b54')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,1.0))
    fig.subplots_adjust(top=.78,bottom=.17,left=.09,right=.985,wspace=.20)
    fig.savefig(ROOT/'paper/figures/measured-and-unseen.pdf',bbox_inches='tight',metadata={'Creator':'Matplotlib'})
    fig.savefig(ROOT.parent/'doc/work-output/1202-vla-action-head/measured-and-unseen.svg',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
