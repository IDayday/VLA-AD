"""Render measured command-replacement effects and end-to-end time from native, paired submissions."""
from pathlib import Path
import os
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'cache/matplotlib')
sys.path.append('/mnt/workspace/Alpamayo/public/envs/alpasim-common/lib/python3.12/site-packages')
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                            'svg.fonttype':'none','pdf.fonttype':42})
import matplotlib.pyplot as plt
from pack_labels import atomic_json
from residual_panel import read,sha

out=ROOT/'results/figures';out.mkdir(exist_ok=True,parents=True)
same=ROOT/'results/matched-history-terms-v1/TEST.json'
raw=ROOT/'results/history-outcome-attribution-v1/raw-TEST.json'
latp=ROOT/'evidence/lazy-latency-128/PASS.json';lat=read(latp)['timing']
if same.is_file():
    src=same
    checked=read(same)
    values=checked['observed_controls']
    names=[('request-metric-first','Four-frame request'),('online-constrained','Persistent memory')]
    title='NAVTEST, matched strength'
else:
    src=raw
    checked=read(raw)
    values={n:v['effects'] for n,v in checked['results'].items()}
    names=[('history-previous-vla',r'Raw window ($\beta=.005$)'),('online-memory',r'Persistent ($\beta=.01$)')]
    title='NAVTEST, fixed operating points'
if checked['status']!='PASS' or read(latp)['dense_action_disagreements']!=0:raise ValueError('Unverified scientific sources')
cols=['#11736b','#b45324']
fig,(left,right)=plt.subplots(1,2,figsize=(8.1,2.7),gridspec_kw={'width_ratios':[1.16,.84]})
for j,(name,lab) in enumerate(names):
    rows=[values[name][k] for k in ('current_alone','previous_alone','interaction','total')]
    x=100*np.array([r['mean'] for r in rows]);ranges=100*np.array([r['recording_ci95'] for r in rows])
    left.errorbar(x,np.arange(4)+(j-.5)*.21,xerr=np.vstack((x-ranges[:,0],ranges[:,1]-x)),linestyle='none',
                  color=cols[j],marker=('o','s')[j],markersize=4,capsize=2,elinewidth=1.25,label=lab)
left.set_yticks(range(4),['Current only','Previous only','Joint effect','Total']);left.invert_yaxis()
left.axvline(0,color='#66716e',lw=.75,ls=':');left.set_xlabel('Change in native ePDMS (points)')
left.set_title(title,loc='left',fontsize=9,fontweight='bold');left.legend(frameon=False,loc='upper center',bbox_to_anchor=(.55,-.22),ncol=2,fontsize=7,
           columnspacing=1,handlelength=1.3);left.grid(axis='x',alpha=.15)
items=[('dense-online','Persistent, all 64'),('lazy-online','Persistent, ordered'),('dense-request','Request, all 64'),('lazy-request','Request, ordered')]
for i,(name,lab) in enumerate(items):
    data=lat[name];c=cols[1] if i<2 else cols[0]
    a,b=data['median_ms'],data['p95_ms']
    right.plot([a,b],[i,i],color=c,lw=2);right.plot(a,i,'o',ms=4,color=c);right.plot(b,i,'|',ms=7,color=c)
right.axvline(500,ls=':',lw=.9,color='#333');right.text(509,3.55,'500 ms',fontsize=7,color='#444')
right.set_yticks(range(4),[x[1] for x in items]);right.set_ylim(3.85,-.46);right.set_xlim(300,1230)
right.set_xlabel('Decision time (ms), median to P95');right.set_title('128 measured requests',loc='left',fontsize=9,fontweight='bold')
right.grid(axis='x',alpha=.15)
for ax in (left,right):
    ax.tick_params(length=2.5,labelsize=8)
fig.subplots_adjust(wspace=.64,bottom=.25,top=.89,left=.108,right=.985)
for ext in ('pdf','svg','png'):
    fig.savefig(out/('history-mechanism-latency.'+ext),bbox_inches='tight',dpi=180 if ext=='png' else None)
plt.close(fig)
atomic_json(out/'history-mechanism-latency.json',{'status':'PASS','native_comparison':str(src.relative_to(ROOT)),
            'comparison_sha256':sha(src),'timing_sha256':sha(latp),'matched_beta':same.is_file(),'rows':12146,'timings':128})
