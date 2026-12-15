"""Visualize one recovered and one regressed NAVTEST example without using them for selection."""
import json
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cohorts import TASK,BASE
w=TASK/'work'
scores=pd.read_csv(w/'holdout/edge-single/wide-v2.csv',dtype={'token':str})
scores['change']=scores.new-scores.old
average=scores.groupby('token').change.mean()
examples=[]
for direction in (1,-1):
    sub=scores[(scores.drivable_area_compliance*direction>0)&(scores.change*direction>.25)]
    if sub.empty:sub=scores[scores.change*direction>.25]
    tokens=sorted(set(sub.token))
    # Pick a log whose average seed effect has the same sign; break ties by token.
    valid=[t for t in tokens if average[t]*direction>0]
    token=valid[len(valid)//2]
    row=sub[sub.token==token].sort_values('seed').iloc[0]
    examples.append((token,int(row.seed),float(row.old),float(row.new),float(row.drivable_area_compliance)))
links={}
for p in (BASE/'formal').glob('*-edge-single-test-*/plan.json'):
    d=json.loads(p.read_text())
    for i,c in enumerate(d['cases']):
        if c['token'] in {t[0] for t in examples}:
            links[c['token']]=(c,p.parent/f"rank-{i%d['ranks']:02}"/'predictions'/f"{i//d['ranks']:06}.json")
fig,axes=plt.subplots(1,2,figsize=(8.8,3.8),constrained_layout=True)
records=[]
for ax,(token,seed,old,new,dac) in zip(axes,examples):
    c,ref=links[token]
    idx=c['frame_index']
    log=pickle.loads(Path(c['raw_path']).read_bytes());f=log[idx]
    quat=f['ego2global_rotation'];qw,qx,qy,qz=quat
    yaw=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
    times=np.array([p['timestamp'] for p in log[idx:idx+11]],dtype=np.float64)-f['timestamp']
    xyz=np.stack([p['ego2global_translation'] for p in log[idx:idx+11]])
    delta=(xyz-xyz[0])[:,:2]
    rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    ego=delta@rot
    target=np.arange(9)*500000
    assert times[-1]>=target[-1]
    gt=np.stack([np.interp(target,times,v) for v in ego.T],axis=1)
    traces=[('Logged',gt,'#59615e','--')]
    for name,path,col in [('Original',ref,'#b44d2e'),('Wide',w/'holdout/edge-single/wide'/(token+'.json'),'#007563')]:
        d=json.loads(path.read_text())
        pathxy=np.array(d['plans'][d['seeds'].index(seed)])[:,:2]
        traces.append((name,np.vstack(([0,0],pathxy)),col,'-'))
    for name,xy,col,style in traces:
        ax.plot(-xy[:,1],xy[:,0],marker='.',ms=4,color=col,ls=style,lw=1.8,label=name)
    ax.set_aspect('equal',adjustable='datalim')
    ax.grid(alpha=.15);ax.set_xlabel('Right (m)');ax.set_ylabel('Forward (m)')
    ax.set_title(f'{token}  |  {100*old:.1f} → {100*new:.1f}',fontsize=10)
    ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    records.append(dict(token=token,seed=seed,epdms_old=old,epdms_wide=new,dac_delta=dac,mean_delta_three_seeds=average[token],original=str(ref)))
fig.savefig(TASK.parent/'doc/work-output'/TASK.name/'paths.png',dpi=150)
(w/'case_examples.json').write_text(json.dumps(records,indent=1))
