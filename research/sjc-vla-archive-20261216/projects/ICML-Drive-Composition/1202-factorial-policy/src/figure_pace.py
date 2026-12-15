from pathlib import Path
import json,gzip
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from analyze import summarize
root=Path(__file__).resolve().parents[1]
frames=[]
for f in sorted((root/"results/projection/clock-v1-test/inputs").glob("*.jsonl.gz")):
    with gzip.open(f,'rt') as h:frames.extend(json.loads(l) for l in h)
assert len(frames)==len({r['token'] for r in frames})==12146
fig,axs=plt.subplots(1,2,figsize=(7.05,2.75))
colors=['#58727f','#b35432','#147778']
labels=['Supervised','Reinforced','Clock refit']
logs=pd.Series([r['log_id'] for r in frames]).str.replace(r"_\d+_\d+$","",regex=True)
xx=np.arange(1,9)
A=np.stack([xx*0+1,xx],axis=1)
for key,col,lab in zip(('aa','bb','anchored'),colors,labels):
    poses=np.array([r['candidates'][key] for r in frames])[:,:,:2]
    speed=2*np.linalg.norm(np.diff(poses,axis=1,prepend=np.zeros_like(poses[:,:1])),axis=2)
    residual=speed-speed@A@np.linalg.pinv(A)
    vals=summarize(pd.DataFrame(residual),logs)
    mus,lo,hi=np.array([[s[k] for s in vals.values()] for k in ['mean','lo','hi']])
    axs[0].plot(xx/2,mus,color=col,lw=1.7,marker='o',ms=3,label=lab)
    axs[0].fill_between(xx/2,lo,hi,color=col,alpha=.16)
axs[0].set(xlabel="Horizon time (s)",ylabel="Detrended segment speed (m/s)")
axs[0].axhline(0,color='gray',lw=.5);axs[0].set_xticks([.5,1,1.5,2,2.5,3,3.5,4])
raw=root/'results/v2/qwen-revision'
def energy(pair,key):
    return np.sort(np.sqrt(pd.read_csv(raw/f'{pair}-jerk.csv.gz')[key].clip(lower=0)))
for arr,col,lab in zip([energy('aa-bb','original_rms2'),energy('aa-bb','changed_rms2'),energy('bb-anchored','changed_rms2')],colors,labels):
    axs[1].plot(arr,np.arange(1,len(arr)+1)/len(arr),color=col,lw=1.7,label=lab)
axs[1].axvline(1,lw=1,dashes=(3,2),color='#38454c');axs[1].set(xlim=(0,3),ylim=(0,1),xlabel="Jerk revision / gate threshold",ylabel="Cumulative fraction of pairs")
for ax,title in zip(axs,('Within a requested plan','Between adjacent executed plans')):
    ax.tick_params(labelsize=7);ax.spines[['right','top']].set_visible(False)
    ax.grid(alpha=.13);ax.set_title(title,fontsize=10,loc='left',weight='bold')
axs[1].legend(loc='lower right',fontsize=7,frameon=False)
fig.tight_layout(w_pad=1.4)
for ext in ('png','pdf'):fig.savefig(root/('paper/figs/pace.'+ext),bbox_inches='tight',dpi=180)
