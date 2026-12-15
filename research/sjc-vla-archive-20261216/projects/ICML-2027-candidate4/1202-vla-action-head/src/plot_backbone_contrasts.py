"""Plot the same paired rank-versus-single supervision contrast in both VLMs."""
import json
import os
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(TASK/'runtime/report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    first = json.loads((TASK/'records/frozen-navsim-paired.json').read_bytes())
    second = json.loads((TASK/'results/qwen-final-v1/complete.json').read_bytes())
    if second['status'] != 'accepted_qwen_front_only_separate_confirmations':
        raise ValueError('Use the complete, frozen Qwen test results')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig, axes = plt.subplots(1,3,figsize=(7.02,1.95),sharey=True,layout='constrained')
    labels = ['ReCogDrive · warm (3)','Qwen-Drive · scratch (2)','Qwen-Drive · warm (3)']
    for ax, proto, title in zip(axes, ('v1','v2','navhard'), ('NAVTEST PDMS','NAVTEST ePDMS','NavHard two-stage')):
        source = first['protocols'][proto]['paired']['seed_mean_minus_control']['recording']
        series = [(source['mean'],source['ci95'])]
        for schedule in ('scratch','grid'):
            r = second['protocols'][proto]['separate_families'][schedule]
            s = r['primary_paired_statistics']['matched_training_seed_mean']['by_recording']
            series.append((s['point_difference_pp'],s['ci95_bootstrap']))
        ax.axvline(0,color='#80928c',lw=.9,ls='--')
        for y,(p,(lo,hi)) in enumerate(series):
            color = '#17596a' if y == 0 else '#ab5335'
            ax.errorbar(p,y,xerr=np.array([[p-lo],[hi-p]]),fmt=['o','s','D'][y],
                        ms=4.8,lw=1.6,color=color,capsize=2.5)
        ax.set_title(title,fontsize=9,pad=7)
        ax.set_yticks(range(3),labels)
        ax.set_ylim(2.5,-.5)
        ax.spines[['left','top','right']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.grid(axis='x',alpha=.14)
        if proto == 'navhard':
            ax.set(xlim=(-1.05,4.35),xticks=[-1,0,1,2,3,4])
        else:
            ax.set(xlim=(-.69,.7),xticks=[-.5,0,.5])
    fig.supxlabel('Paired score difference (rank levels minus a single level, points)',fontsize=8)
    fig.savefig(TASK/'paper/figures/backbone-contrasts.pdf',bbox_inches='tight',pad_inches=.04)
    fig.savefig(TASK.parent/'doc/work-output/1202-vla-action-head/backbone-contrasts.svg',
                bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


if __name__ == '__main__':
    main()
