"""Score each policy with frozen NAVSIM and aggregate with its true preceding frame."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TASK=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from contract import WORK, read, write
from score import runtime, scoring, score_case

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['smoke','dev','holdout'])
    p.add_argument('model')
    p.add_argument('version',type=int,choices=[1,2])
    p.add_argument('variants',nargs='+')
    a=p.parse_args()
    runtime(a.version)
    os.environ['NAVSIM_EXP_ROOT']=str(TASK/'work/cache')
    from aggregate import official_v2
    cases=read(TASK/'work'/f'{a.stage}.json')
    endpoints=[c['token'] for c in cases if c['endpoint']]
    split='TEST' if a.stage=='holdout' else 'TUNE'
    root=TASK/'work'/a.stage/a.model
    settings=scoring(a.version)
    for variant in a.variants:
        records=[]
        for c in cases:
            pred=read(root/variant/(c['token']+'.json'))
            records.extend(score_case(a.version,c,pred,settings))
        df=pd.DataFrame(records)
        rows=[]
        for seed, group in df.groupby('seed'):
            official=WORK/'summary'/f'v{a.version}'/a.model/f'{split}-{seed}.csv'
            baseline=pd.read_csv(official,dtype={'token':str}).set_index('token').loc[endpoints]
            final=official_v2(group.copy())[0] if a.version==2 else group
            selected=final.set_index('token').loc[endpoints]
            if a.version==2 and not np.array_equal(selected.two_frame_extended_comfort.notna(),baseline.two_frame_extended_comfort.notna()):
                raise ValueError('EC neighbor coverage differs from the complete official split')
            values=pd.DataFrame(dict(seed=seed,old=baseline.score,new=selected.score))
            for field in ('drivable_area_compliance','ego_progress','no_at_fault_collisions','time_to_collision_within_bound'):
                values[field]=selected[field]-baseline[field]
            rows.append(values.reset_index())
        paired=pd.concat(rows,ignore_index=True)
        paired.to_csv(root/f'{variant}-v{a.version}.csv',index=False)
        per_log=paired.groupby('token')[['old','new']].mean()*100
        delta=(per_log.new-per_log.old).to_numpy()
        draws=np.random.default_rng(11).choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
        write(root/f'{variant}-v{a.version}.json',dict(endpoints=len(delta),seeds=sorted(map(int,df.seed.unique())),
              old=float(per_log.old.mean()),new=float(per_log.new.mean()),delta=float(delta.mean()),
              ci=np.quantile(draws,[.025,.975]).tolist(),plus=int((delta>1e-7).sum()),minus=int((delta< -1e-7).sum())))
if __name__=='__main__':
    main()
