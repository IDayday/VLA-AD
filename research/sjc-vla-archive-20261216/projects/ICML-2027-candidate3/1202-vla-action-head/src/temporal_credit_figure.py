"""Compare driving scores and the observed finite memory horizon on independent units."""
import os,sys
from pathlib import Path
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
sys.path.append('/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    train=ROOT/'evidence/policy-credit-v1/hold.json';dev=ROOT/'results/policy-credit-real-v1/TUNE-dev/summary.json'
    memory=ROOT/'evidence/history-sync-screen-v1.json'
    t=read(train);v=read(dev)['scores']['v2.2'];h=read(memory)['results']
    plt.rcParams.update({'font.size':8.6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(9.1,3.38),gridspec_kw={'width_ratios':[1.15,1.]})
    ax=axes[0];colors=['#126c59','#aa592e'];modes=[('base','Original spatial head'),('incoming2','Scaled one-sided credit'),('slot','Same-slot labels')]
    for i,(key,name) in enumerate(modes):
        for j,z in enumerate([t['paired']['joint__'+key]['v2'],v['paired']['joint__'+key]['score']]):
            est=100*z['difference'];lo,hi=np.asarray(z['ci95'])*100
            ax.errorbar(est,2-i+.13*(1-2*j),xerr=[[est-lo],[hi-est]],fmt=('o','s')[j],c=colors[j],ms=4.6,lw=1.5,capsize=2.8)
    ax.axvline(0,color='#697c77',lw=.85,ls='--');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.set_yticks([2,1,0],[name for _,name in modes]);ax.set_ylim(-.45,2.42)
    ax.set_xlabel('Joint credit minus comparator (ePDMS points)')
    ax.set_title('Does joint training improve the issued action?',loc='left',fontsize=9,fontweight='bold')
    ax.legend(handles=[plt.Line2D([],[],color=c,marker=m,ms=4,lw=1.1,label=l) for c,m,l in zip(colors,['o','s'],['Training-domain holdout, 22 recordings','Development, 6 recordings'])],
              loc='upper left',bbox_to_anchor=(-.02,-.22),frameon=False,fontsize=7.8)
    ax=axes[1];axis=np.array([1,2,3])
    styles=[('.005','0.005','#126c59'),('.01','0.01','#81518d')]
    data={}
    for _,beta,color in styles:
        rows=[h[beta][str(d)]['hold']['metrics'] for d in axis]
        for metric,line,mark in [('exact_all_starts','-','o'),('single_seed_equals_online','--','s')]:
            yy=100*np.array([r[metric]['mean'] for r in rows]);ci=100*np.array([r[metric]['recording_ci95'] for r in rows])
            label=('All starts' if line=='-' else 'Point replay')+f', β={beta}'
            ax.plot(axis,yy,ls=line,color=color,marker=mark,ms=3.8,lw=1.4,label=label)
            if line=='-':ax.fill_between(axis,ci[:,0],ci[:,1],color=color,alpha=.10,linewidth=0)
            data[beta+'/'+metric]=yy.tolist()
    ax.set_xticks(axis);ax.set_ylim(0,105);ax.set_ylabel('Agreement (%)');ax.set_xlabel('Observed transitions');ax.grid(axis='y',alpha=.2)
    ax.set_title('How long can an earlier command matter?',loc='left',fontsize=9,fontweight='bold')
    ax.legend(loc='upper center',bbox_to_anchor=(.48,-.24),ncol=2,frameon=False,fontsize=7.5,columnspacing=1.,handlelength=1.6)
    fig.subplots_adjust(left=.15,right=.987,bottom=.29,top=.89,wspace=.54)
    out=ROOT/'results/figures'
    for ext in ('pdf','svg','png'):fig.savefig(out/('temporal-credit-and-history.'+ext),bbox_inches='tight',pad_inches=.12,dpi=170 if ext=='png' else None)
    plt.close(fig)
    atomic_json(out/'temporal-credit-and-history.json',{'fits':sha(train),'dev':sha(dev),'history':sha(memory),'three_edge_population':h['0.005']['3']['hold']['endpoints'],'history_plot':data})

if __name__=='__main__':main()
