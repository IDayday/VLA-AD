"""Inspect matched at-fault flips at the original scorer's first collision instant."""
import gzip,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from v2 import score as v
root=Path(__file__).resolve().parents[1]
cases=json.loads((root/"results/collision-cases/matched.json").read_text())
chosen=[next(r for r in cases if r['hit']==k) for k in ('bb','anchored')]
ids={r["token"] for r in chosen}
bindings={r["token"]:r for r in v.read_json(v.BINDING)["TEST"] if r["token"] in ids}
plans={}
for f in (root/"results/projection/clock-v2-test/inputs").glob('*.jsonl.gz'):
    for r in map(json.loads,gzip.open(f,'rt')):
        if r['token'] in ids:plans[r['token']]=r['candidates']
v.initialize('TEST',root/"results/collision-cases")
sc=v.settings[2];original=sc.score_proposals
snapshot={}
def capture(*args,**kw):
    scored=original(*args,**kw)
    if len(args[0])==2:
        ego=sc._ego_polygons[1,tick];env=sc._observation[tick]
        nearby=env.query(ego.buffer(3),predicate="intersects")
        geom=[(env.tokens[int(i)],list(env[env.tokens[int(i)]].exterior.coords)) for i in nearby
              if sc._observation.red_light_token not in env.tokens[int(i)] and env[env.tokens[int(i)]].geom_type=="Polygon"]
        snapshot[(tok,name)]={"ego":list(ego.exterior.coords),"objects":geom}
    return scored
sc.score_proposals=capture
fig,axes=plt.subplots(2,2,figsize=(6.8,4.0),gridspec_kw={'width_ratios':[1,1.4]})
for i,r in enumerate(chosen):
    tok=r['token'];tick=round(r['impact_t']*10)
    for name in ('bb','anchored'):
        v.score_case(2,bindings[tok],{"token":tok,"candidate_count":1,"model":"illustration","seeds":[0],"plans":[plans[tok][name]]},v.settings)
    xy=np.array(r['bb']['xy']); v0=xy[-1]-xy[0];norm=np.linalg.norm(v0)
    v0=v0/norm if norm>0 else np.array([1.,0.]);side=np.array([-v0[1],v0[0]])
    center=np.asarray(snapshot[tok,'bb']['ego']).mean(0)
    def local(points):
        return (np.asarray(points)-center)@np.stack([side,v0]).T
    ax=axes[i,0]
    for token,p in snapshot[tok,r['hit']]['objects']:
        ax.add_patch(Polygon(local(p),facecolor='#c6c2b7',edgecolor='#756e65',alpha=.85,lw=1))
    for name,color in [('bb','#b35432'),('anchored','#147778')]:
        ax.add_patch(Polygon(local(snapshot[tok,name]['ego']),fill=False,edgecolor=color,lw=1.6,linestyle='-' if name=='bb' else '--'))
    ax.autoscale_view(); ax.set_aspect('equal');ax.set(xticks=[],yticks=[])
    ax.set_title(f"{'Removed' if r['hit']=='bb' else 'Introduced'} collision, {r['impact_t']:.1f} s",fontsize=9)
    ax=axes[i,1]
    for name,color in [('bb','#b35432'),('anchored','#147778')]:
        ax.plot(np.arange(41)/10,r[name]['vx'],color=color,label='Original RL' if name=='bb' else 'Clock refit')
    ax.axvline(r['impact_t'],ls=':',c='#535656',lw=1)
    ax.set_ylabel('Speed (m/s)',fontsize=8);ax.tick_params(labelsize=7);ax.spines[['top','right']].set_visible(False)
    if i==0:ax.legend(frameon=False,fontsize=7)
    if i==1:ax.set_xlabel('Tracking horizon (s)',fontsize=8)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(root/('paper/figs/collision-cases.'+ext),dpi=180,bbox_inches='tight')
