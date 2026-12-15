"""Supervise this frozen development round and publish paired scientific receipts."""
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from checkpoint import ROOT,TASK,checked,digest,read,save
from index import main as refresh_index

COHORT='dev96'
VERSIONS=['v000-wide','v001-brown-front','v002-brown-cross','v003-native-front','v004-native-cross','v005-action-half','v006-action-zero']

def comparison():
    results={}
    for version in VERSIONS:
        rows={}
        for metric in (1,2):
            base=pd.read_csv(TASK/f'records/v000-wide/{COHORT}/v{metric}.csv',dtype={'token':str})
            item=pd.read_csv(TASK/f'records/{version}/{COHORT}/v{metric}.csv',dtype={'token':str})
            joined=base.merge(item,on=['token','seed','log'],validate='one_to_one',suffixes=('_baseline','_trial'))
            assert len(joined)==len(base)==len(item)==96 and joined.seed.unique().tolist()==[20261121]
            assert joined.log.nunique()==96
            delta=100*(joined.score_trial-joined.score_baseline).to_numpy()
            draws=np.random.default_rng(26).choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
            rows[metric]=dict(baseline=float(100*joined.score_baseline.mean()),trial=float(100*joined.score_trial.mean()),
                              delta=float(delta.mean()),log_ci=np.quantile(draws,[.025,.975]).tolist(),
                              wins=int((delta>1e-7).sum()),losses=int((delta< -1e-7).sum()))
        results[version]=dict(archive=digest(checked(version)/'CHECKPOINT.json'),metrics=rows)
        save(TASK/f'records/{version}/{COHORT}/PAIRED.json',results[version])
    save(TASK/'records/dev96-paired.json',results)

if __name__=='__main__':
    pool=TASK.parents[1]/'compute-pool/pools/main'
    while True:
        states={}
        for version in VERSIONS:
            for phase in ('infer','score'):
                name=f'edge85-{version}-{COHORT}-{phase}'
                term=pool/'results'/(name+'.json')
                start=pool/'claims'/name/'STARTED.json'
                if term.exists():
                    status=read(term)['status']
                elif start.exists():status='running'
                elif (pool/'invalid'/(name+'.json')).exists():status='invalid'
                else:status='queued'
                states[name]=status
        save(TASK/'work/dev96-status.json',dict(time=time.time(),states=states))
        refresh_index()
        if any(s not in ('queued','running','COMPLETE') for s in states.values()):
            raise RuntimeError(f'Development round requires recovery: {states}')
        if all(s=='COMPLETE' for s in states.values()):
            for version in VERSIONS:assert read(TASK/f'records/{version}/{COHORT}/ACCEPTED.json')['status']=='accepted'
            comparison();refresh_index();break
        time.sleep(60)
