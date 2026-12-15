"""Check gains by noise seed, navigation direction and independent collection session."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from cohorts import TASK
w=TASK/'work'
meta=pd.read_csv(w/'observations.csv',dtype={'token':str})[['token','cmd','log']]
out={}
for protocol,path,var in [('1.5 (raw 10 Hz)',w/'frequency/holdout/1.5','dense'),('Edge (standard)',w/'holdout/edge-single','wide')]:
    out[protocol]={}
    for v in [1,2]:
        f=pd.read_csv(path/f'{var}-v{v}.csv',dtype={'token':str}).merge(meta,on='token',validate='many_to_one')
        f['delta']=100*(f.new-f.old)
        g=f.groupby(['token','log','cmd'],as_index=False).delta.mean()
        sessions=g.log.str.rsplit('_',n=2).str[0]
        groups=g.groupby(sessions).delta.agg(['sum','count'])
        ix=np.random.default_rng(26).integers(0,len(groups),(10000,len(groups)))
        draws=groups['sum'].to_numpy()[ix].sum(axis=1)/groups['count'].to_numpy()[ix].sum(axis=1)
        out[protocol][str(v)]=dict(seeds=f.groupby('seed').delta.mean().to_dict(),sessions=len(groups),
           session_ci=np.quantile(draws,[.025,.975]).tolist(),by_command=g.groupby('cmd').delta.mean().to_dict())
(w/'pilot-sensitivity.json').write_text(json.dumps(out,indent=1))
