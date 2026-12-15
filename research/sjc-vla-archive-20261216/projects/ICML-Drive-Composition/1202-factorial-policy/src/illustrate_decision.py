"""Select a turning scene by an outcome-independent input rule and visualize its timing change."""
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
data=ROOT/"results/projection/clock-v1-test/inputs"
curves=[]
for file in sorted(data.glob("*.jsonl.gz")):
    for r in map(json.loads,gzip.open(file,"rt")):
        b=np.asarray(r["candidates"]["bb"])
        length=np.linalg.norm(np.diff(np.vstack([np.zeros(2),b[:,:2]]),axis=0),axis=1).sum()
        if length>=15 and length<=45 and abs(b[-1,2])>np.pi/4:
            curves.append((r["token"],b,np.asarray(r["candidates"]["anchored"])))
# Exactly one example chosen without any score or measured outcome.
curves.sort(key=lambda x:x[0])
token,old,new=curves[len(curves)//2]
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.8,2.65),gridspec_kw={"width_ratios":[1,1.8]})
ts=.5*np.arange(1,9)
for key,p,col,marker in [('Reinforced',old,'#b35432','o'),('Clock refit',new,'#147778','x')]:
    xy=np.vstack([np.zeros(2),p[:,:2]])
    speeds=np.linalg.norm(np.diff(xy,axis=0),axis=1)*2
    ax.plot(xy[:,1],xy[:,0],color=col,ls='-' if key=='Reinforced' else '--',lw=1)
    ax.scatter(xy[1:,1],xy[1:,0],s=26,facecolors='none' if marker=='o' else col,edgecolors=col,marker=marker)
    bx.plot(ts,speeds,'-',marker=marker,ms=5,color=col,label=key)
ax.invert_xaxis();ax.set_aspect('equal');ax.set_xlabel('Left (m)');ax.set_ylabel('Forward (m)')
bx.set_xlabel('End of segment (s)');bx.set_ylabel('Segment speed (m/s)')
bx.legend(fontsize=8,frameon=False)
for a in (ax,bx):
    a.spines[['top','right']].set_visible(False);a.tick_params(labelsize=8);a.grid(alpha=.15)
fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(ROOT/('paper/figs/decision-example.'+ext),dpi=200,bbox_inches='tight')
(ROOT/'results/decision-example.json').write_text(json.dumps({'token':token,'eligible':len(curves),'selection':'Median token among native RL plans with 15-45 m route and absolute terminal heading exceeding 45 degrees'},indent=2))
