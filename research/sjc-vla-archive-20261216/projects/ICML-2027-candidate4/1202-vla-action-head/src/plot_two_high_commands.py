"""Plot the exact losses for the three-command counterexample in the manuscript."""
import os
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(TASK/'runtime/report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    x = np.linspace(-1.45,1.45,581)
    logistic = lambda t: np.logaddexp(0,t/.25)/np.log(2)
    pair = (logistic(.5+x)+logistic(.5-x))/2
    level = logistic(.5-np.abs(x))
    fig, ax = plt.subplots(figsize=(3.28,2.05),layout='constrained')
    ax.axvspan(-.5,.5,color='#ecd8c9',alpha=.62)
    ax.plot(x,pair,color='#155d70',lw=1.8,label='Mean of both comparisons')
    ax.plot(x,level,color='#a44d32',lw=1.8,ls='--',label='Nearest high vs. low')
    zero = logistic(.5)
    ax.scatter([0],[zero],color='#155d70',s=20,zorder=4)
    ax.annotate('pairwise optimum',(0,zero),(.23,4.5),fontsize=7,ha='left',
                arrowprops={'arrowstyle':'->','lw':.65,'color':'#3c4b4d'})
    ax.set(xlim=(-1.45,1.45),ylim=(-.1,6.3),xticks=[-1,-.5,0,.5,1],yticks=[0,2,4,6],
           xlabel='Output coordinate',ylabel='Loss')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
    ax.legend(loc='upper center',bbox_to_anchor=(.47,1.30),frameon=False,fontsize=7,
              ncol=1,handlelength=2.3,labelspacing=.15)
    fig.savefig(TASK/'paper/figures/two-good-commands.pdf',bbox_inches='tight',pad_inches=.04)
    fig.savefig(TASK.parent/'doc/work-output/1202-vla-action-head/two-good-commands.svg',
                bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


if __name__ == '__main__':
    main()
