"""Reconcile full results, the existing pilot, the new logs and frame-level evidence."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cohorts import TASK
w=TASK/'work'
root=w/'full'
hold=json.loads((w/'holdout.json').read_text());pilot={c['token'] for c in hold if c['endpoint']}
logs_seen={c['log_name'] for c in hold}
obs=pd.read_csv(w/'observations.csv',dtype={'token':str})[['token','cmd']]
ref=json.loads((w/'reference_by_command.json').read_text())
out={}
def summary(pair):
    scene=pair.groupby(['log','token'],as_index=False)[['old','new']].mean()
    scene['delta']=100*(scene.new-scene.old)
    groups=scene.groupby(scene.log.str.rsplit('_',n=2).str[0]).delta.agg(['sum','count'])
    ix=np.random.default_rng(26).integers(0,len(groups),(10000,len(groups)))
    delta=groups['sum'].to_numpy()[ix].sum(axis=1)/groups['count'].to_numpy()[ix].sum(axis=1)
    return dict(scenes=len(scene),logs=scene.log.nunique(),sessions=len(groups),old=100*scene.old.mean(),new=100*scene.new.mean(),
                delta=scene.delta.mean(),ci=np.quantile(delta,[.025,.975]).tolist())
for v in (1,2):
    pair=pd.read_csv(root/f'v{v}-paired.csv',dtype={'token':str}).merge(obs,on='token',validate='many_to_one')
    official=json.loads((root/f'v{v}.json').read_text())
    assert abs(official['delta']-summary(pair)['delta'])<1e-8
    current=pair[pair.token.isin(pilot)].sort_values(['token','seed'])
    prior=pd.read_csv(w/f'holdout/edge-single/wide-v{v}.csv',dtype={'token':str}).sort_values(['token','seed'])
    assert list(zip(current.token,current.seed))==list(zip(prior.token,prior.seed))
    error=float(np.max(np.abs(current.new.to_numpy()-prior.new.to_numpy())))
    # Different PPU runs may have bounded numerical divergence. Report it explicitly.
    out[str(v)]=dict(full=summary(pair),pilot_error=error,other_tokens=summary(pair[~pair.token.isin(pilot)]),
                    other_logs=summary(pair[~pair.log.isin(logs_seen)]),
                    by_command={str(int(k)):summary(g) for k,g in pair.groupby('cmd')},
                    per_seed={str(int(k)):{x:float(g[x].mean()*100) for x in ['old','new']} for k,g in pair.groupby('seed')},
                    components={c:[float(pair[c+'_old'].mean()*100),float(pair[c+'_new'].mean()*100)] for c in ['no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound']})
(root/'statistics.json').write_text(json.dumps(out,indent=2))
