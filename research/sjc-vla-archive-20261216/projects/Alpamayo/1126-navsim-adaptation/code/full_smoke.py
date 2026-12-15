"""Check new full-split scorer I/O on frozen holdout predictions and existing paired scores."""
from pathlib import Path
import sys
import os
import pickle
import pandas as pd
import numpy as np
import full
from cohorts import TASK
from contract import read,write
v=int(sys.argv[1])
full.ROOT=TASK/'work/full-smoke'
src=full.ROOT/'part-00'
w=TASK/'work'
cases=read(w/'holdout.json')[:8]
# Select complete log pairs only.
last=cases[-1]
if not last['endpoint']:cases=cases[:-1]
write(src/'cases.json',cases)
for i,c in enumerate(cases):
    p=src/'predictions'/f'rank-{i%16:02}'/(c['token']+'.json')
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():p.symlink_to(w/'holdout/edge-single/wide'/(c['token']+'.json'))
full.worker('cpuworker','wide',0,0,1,v)
raw=pickle.loads((src/f'v{v}-r00.pkl').read_bytes())
from aggregate import official_v2
prev=pd.read_csv(w/f'holdout/edge-single/wide-v{v}.csv',dtype={'token':str}).set_index(['token','seed'])
errors=[]
for seed,grp in raw.groupby('seed'):
    final=official_v2(grp)[0] if v==2 else grp
    now=final.set_index('token')['score']
    errors.extend(abs(now.at[c['token']]-prev.at[(c['token'],seed),'new']) for c in cases if c['endpoint'])
assert max(errors)<1e-9
write(full.ROOT/f'accepted-{v}.json',dict(status='accepted',cases=len(cases),paired_scores=len(errors),max_error=max(errors)))
