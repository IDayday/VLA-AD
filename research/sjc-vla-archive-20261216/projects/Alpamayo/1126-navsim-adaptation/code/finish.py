"""Resolve the independent route follow-up and publish only held-out validated defaults."""
import json
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
from cohorts import TASK
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import read,write
work=TASK/'work'
models=['1.5','edge-single']
def stats(folder,variant):
    records=[]
    for v in [1,2]:
        s=read(folder/f'{variant}-v{v}.json')
        d=pd.read_csv(folder/f'{variant}-v{v}.csv',dtype={'token':str})
        assert len(d)==96*3 and d.token.nunique()==96
        diff=(d.new-d.old).groupby(d.token).mean().to_numpy()*100
        draws=np.random.default_rng(11).choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
        records.append(dict(delta=s['delta'],adjusted_ci=np.quantile(draws,[.0125,.9875]).tolist()))
    return records
while True:
    all_ready=True
    candidates={}
    for m in models:
        dev=work/'route/dev'/m
        if not (dev/'ACCEPTED.json').is_file():
            all_ready=False
            continue
        route_dev=[read(dev/f'route-v{i}.json')['delta'] for i in [1,2]]
        route_pass=min(route_dev)>0
        hold=work/'route/holdout'/m
        if route_pass and not (hold/'ACCEPTED.json').exists():
            if not (work/f'navadapt1126-route-holdout-{m}-gpu-receipt.json').exists():
                subprocess.run([sys.executable,'-B',TASK/'code/submit_route.py','holdout',m],check=True)
            all_ready=False
            continue
        if not (work/f'choice-{m}.json').exists():
            all_ready=False
            continue
        selected=read(work/f'choice-{m}.json')['selected']
        root=work if selected['phase']=='standard' else work/selected['phase']
        regular=root/'holdout'/m
        if not (regular/'ACCEPTED.json').exists():
            all_ready=False
            continue
        records=[dict(variant=selected['variant'],dev_mean=selected['mean'],holdout=stats(regular,selected['variant']))]
        if route_pass:records.append(dict(variant='route',dev_mean=float(np.mean(route_dev)),holdout=stats(hold,'route')))
        candidates[m]=records
    if all_ready and (work/'policy.json').is_file():
        break
    time.sleep(60)
defaults={}
for m,records in candidates.items():
    valid=[r for r in records if all(v['adjusted_ci'][0]>0 for v in r['holdout'])]
    defaults[m]=max(valid,key=lambda r:r['dev_mean'])['variant'] if valid else 'baseline'
write(work/'final.json',dict(status='accepted',comparisons=candidates,policy=defaults))
write(work/'policy.json',defaults)
subprocess.run([sys.executable,'-B',TASK/'code/report.py'],check=True)
