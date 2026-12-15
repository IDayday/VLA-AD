"""Offline illustration on confirmation endpoints, after prediction and scoring."""
from pathlib import Path
import os
import pickle
import sys
import numpy as np
import pandas as pd
from checkpoint import TASK,checked,read,save
cache=TASK/'work/figure-cache'; cache.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(cache)
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/work/hugsim/runtime/deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
name='v008-original-residual'
sys.path.insert(0,str(checked(name)/'policy'))
from calibrate import poses_in_current
r=TASK/'records'/name/'confirm768'
df=pd.read_csv(r/'v2-paired.csv',dtype={'token':str})
g=df[df.seed==20261121].copy(); g['delta']=100*(g.new-g.old)
rows={}
for f in sorted((r/'inputs').glob('part-*.json')):
    for c in read(f):
        if c['endpoint']:rows[c['token']]=(f.stem,c)
assert len(rows)==len(g)==768
fig,ax=plt.subplots(1,2,figsize=(9.5,4.4),layout='constrained')
receipt={}
for idx,(direction,subset) in enumerate([('Improved',g[g.delta>1e-5]),('Declined',g[g.delta< -1e-5])]):
    pick=subset.sort_values(['delta','token']).iloc[len(subset)//2]
    token=pick.token;part,c=rows[token];i=c['frame_index']
    scenes=pickle.loads(Path(c['raw_path']).read_bytes());gt=poses_in_current(scenes[i+1:i+9],scenes[i])
    pred=TASK/'work/confirm768'/name/part/'predictions'/(token+'.json')
    original,corrected=(read(Path(c['prediction'])),read(pred))
    assert original['token']==corrected['token']==token and original['seeds'][0]==corrected['seeds'][0]==20261121
    panel=ax[idx]
    for label,a,col,mark in [('Human',gt,'#686968','x'),('Edge',np.asarray(original['plans'][0]),'#a25721','^'),('Edge + residual',np.asarray(corrected['plans'][0]),'#176951','o')]:
        path=np.vstack(([0,0],a[:,:2]))
        panel.plot(path[:,0],path[:,1],label=label,color=col,marker=mark,linewidth=1.6,markersize=4)
    panel.set(xlabel='Forward (m)',ylabel='Left (m)',title=f'{direction}   {100*pick.old:.1f} → {100*pick.new:.1f}')
    panel.set_aspect('equal',adjustable='datalim');panel.grid(alpha=.21);panel.legend(fontsize=8)
    receipt[direction]=dict(token=token,seed=20261121,group_count=len(subset),group_total=len(g),score_original=pick.old,score_residual=pick.new)
out=TASK.parent/'doc/work-output'/TASK.name/'confirm-paths.svg'
fig.savefig(out,bbox_inches='tight');plt.close(fig)
save(r/'figure.json',receipt)
