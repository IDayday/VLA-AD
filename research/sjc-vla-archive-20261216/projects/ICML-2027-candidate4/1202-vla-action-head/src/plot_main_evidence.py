"""Generate publication figures directly from per-scene simulator scores and LP witnesses."""
import json
import os
from pathlib import Path
import numpy as np
task=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(task/'runtime/report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def session_ci(x,sessions,seed):
    g,inv=np.unique(sessions,return_inverse=True)
    numer=np.bincount(inv,weights=x);den=np.bincount(inv)
    j=np.random.default_rng(seed).integers(len(g),size=(4000,len(g)))
    return np.quantile(numer[j].sum(1)/den[j].sum(1),[.025,.975])

def main():
    out=task/'paper/figures';scratch=task/'records/main-figure-values.json'
    lp=[json.loads(s) for s in (task/'results/physical-preference-feasibility/per-scene.jsonl').read_text().splitlines()]
    full=np.load(task/'records/offgrid-tune/paired_rows.npz');names=['ordinary','reversal','same-sign control']
    colors=['#18586a','#be532e'];markers=['o','s'];values={}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'pdf.fonttype':42})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.7),layout='constrained')
    for v,proto in enumerate(('v1','v2')):
        k=[8,16,32,64];m=[];intervals=[]
        for n in k:
            rows=[r for r in lp if r['size']==n and r['method']==proto+'_all'];assert len(rows)==2048
            x=np.array([r['certified'] for r in rows])*100;s=[r['session'] for r in rows]
            m.append(x.mean());intervals.append(session_ci(x,s,270747))
        intervals=np.array(intervals);ax.fill_between(k,intervals[:,0],intervals[:,1],color=colors[v],alpha=.12)
        ax.plot(k,m,marker=markers[v],lw=1.65,color=colors[v],label='PDMS' if v==0 else 'ePDMS without EC');values[proto+'_certificate']=dict(mean=m,ci95=intervals.tolist())
        q=100*full[proto+'_scores'];x=np.abs(q[:,:,1:]-q[:,:,:1]);means=x.mean(0)
        for j in range(3):
            bx.plot(np.arange(4)+(.08 if v else -.08),means[j],color=colors[v],alpha=.40,ls='-' if j==0 else '--' if j==1 else ':',lw=1)
        aggregate=x.mean(1)
        ci=np.stack([session_ci(aggregate[:,i],full['sessions'],270748) for i in range(4)])
        mu=aggregate.mean(0);bx.errorbar(np.arange(4)+(.08 if v else -.08),mu,yerr=np.abs(ci.T-mu),color=colors[v],fmt=markers[v],ms=4,capsize=2,lw=1.1)
        values[proto+'_absolute_native_error']=dict(per_policy_means=means.tolist(),mean=mu.tolist(),ci95=ci.tolist(),policies=names)
    ax.set_xscale('log',base=2);ax.set_xticks(k,[str(n) for n in k]);ax.set_ylim(0,100);ax.set_xlabel('Actions scored per training scene');ax.set_ylabel('Scenes with a certificate (%)');ax.set_title('(a) Incompatible action preferences',loc='left',fontweight='bold')
    bx.set_xticks(range(4),['64','256','2,048','8,192']);bx.set_ylim(0,15);bx.set_xlabel('Library size');bx.set_ylabel('Absolute score error (points)');bx.set_title('(b) Replacing a direct action by its nearest site',loc='left',fontweight='bold')
    bx.axvline(1.5,color='#899792',ls='--',alpha=.6,lw=.7);bx.text(.48,.05,'TRAIN medoids',ha='center',transform=bx.get_xaxis_transform(),size=7);bx.text(2.5,.05,'Public library',ha='center',transform=bx.get_xaxis_transform(),size=7)
    ax.legend(loc='upper left',frameon=False,fontsize=7)
    for a in [ax,bx]:a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2)
    fig.savefig(out/'preference-and-execution.pdf',bbox_inches='tight');fig.savefig(task.parent/'doc/work-output/1202-vla-action-head/preference-and-execution.svg',bbox_inches='tight');plt.close(fig)
    scratch.write_text(json.dumps(values,indent=2)+'\n')
if __name__=='__main__':main()
