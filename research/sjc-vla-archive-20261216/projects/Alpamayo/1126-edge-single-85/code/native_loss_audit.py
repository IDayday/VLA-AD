"""Explain the frozen v023 score from saved per-seed evaluator outputs."""
from itertools import permutations
from math import factorial
import sys

import numpy as np
import pandas as pd

from checkpoint import TASK, digest, read, save

NAME = 'v023-stock-rig-motion'
RECORD = TASK/'records'/NAME/'persistent-full'
RAW = TASK/'work/persistent'/NAME
NC, DAC, DDC, TLC = ('no_at_fault_collisions', 'drivable_area_compliance',
                     'driving_direction_compliance', 'traffic_light_compliance')
EP, TTC, EC = 'ego_progress', 'time_to_collision_within_bound', 'two_frame_extended_comfort'
ROUTES = {0:'左转', 1:'直行', 2:'右转'}

def account(frame, v, weights):
    gates = [DAC, NC] if v == 1 else [DAC, NC, DDC, TLC]
    mult = frame[gates].prod(axis=1)
    assert frame[gates].notna().all().all()
    # Share simultaneous multiplicative penalties by averaging every order of application.
    losses = pd.DataFrame(0., index=frame.index, columns=gates)
    for order in permutations(gates):
        remaining = np.ones(len(frame))
        for gate in order:
            value = frame[gate].to_numpy()
            losses[gate] += remaining*(1-value)/factorial(len(gates))
            remaining *= value
    weight = frame[list(weights)].notna().mul(pd.Series(weights), axis=1)
    weighted_loss = (1-frame[list(weights)]).fillna(0)*weight
    weighted_loss = weighted_loss.div(weight.sum(axis=1), axis=0).mul(mult, axis=0)
    losses = losses.join(weighted_loss)
    np.testing.assert_allclose(1-losses.sum(axis=1),frame.score,atol=1e-10,rtol=0)
    mass = (1 / frame.groupby('seed').seed.transform('size'))/frame.seed.nunique()
    def points(g):
        return (100*losses.loc[g.index].mul(mass.loc[g.index],axis=0).sum()).to_dict()
    routed = {}
    for cmd,g in frame.groupby('cmd'):
        routed[ROUTES[int(cmd)]] = dict(score=float(100*np.average(g.score,weights=mass.loc[g.index])),
            tokens=int(g.token.nunique()),points=points(g),total=float(100*((1-g.score)*mass.loc[g.index]).sum()),
            dac_fail_pct=float(100*np.average(g[DAC]==0,weights=mass.loc[g.index])))
    return dict(valid=len(frame),score=float(100*np.dot(frame.score,mass)),points=points(frame),
        gate_points=float(100*np.dot(1-mult,mass)),gate_zero_pct=float(100*np.dot(mult==0,mass)),
        zero_score_rows=int((frame.score==0).sum()),zero_score_pct=float(100*np.dot(frame.score==0,mass)),
        raw_below_one_pct={key:float(100*np.average(frame.loc[frame[key].notna(),key]<1,weights=mass[frame[key].notna()])) for key in losses},
        routes=routed)

def main():
    sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
    from score import runtime
    from contract import V1_RUN, V2_RUN, retry
    from aggregate import official_v2
    runtime(2)
    cert=read(RECORD/'ACCEPTED.json')
    commands=pd.read_csv(TASK.parent/'1126-navsim-adaptation/work/observations.csv',dtype={'token':str}).set_index('token').cmd
    v1=read(V1_RUN/'inputs/binding.json')['metric']['scorer']
    weights1={EP:v1['progress_weight'],TTC:v1['ttc_weight'],'comfort':v1['comfortable_weight']}
    assert v1['driving_direction_weight']==0
    metrics2=[EP,TTC,'lane_keeping','history_comfort',EC]
    out={}
    for v in (1,2):
        raw=pd.concat([retry(lambda:pd.read_pickle(f)) for f in sorted((RAW/f'scores-v{v}').glob('block-*.pkl'))],ignore_index=True)
        df=raw
        weights=weights1
        if v==2:
            official_weights=np.stack(raw.weighted_metrics_array)
            assert np.all(official_weights==official_weights[0])
            weights=dict(zip(metrics2,official_weights[0]))
            df=pd.concat([official_v2(g.copy())[0] for _,g in raw.groupby('seed')],ignore_index=True)
        certfile=RECORD/f'v{v}-paired.csv'
        assert digest(certfile)==read(RECORD/f'v{v}.json')['csv']
        original=pd.read_csv(certfile,dtype={'token':str}).dropna(subset=['score']).set_index(['seed','token']).score.sort_index()
        actual=df.set_index(['seed','token']).score.sort_index()
        assert actual.index.is_unique and actual.index.equals(original.index)
        np.testing.assert_allclose(actual,original,rtol=0,atol=1e-10)
        df=df.reset_index(drop=True).assign(cmd=df.token.map(commands).to_numpy())
        assert not df.cmd.isna().any()
        out[str(v)]=account(df,v,weights)
        assert abs(out[str(v)]['score']-cert['scores'][str(v)])<1e-8
    for name,pattern in [('IL','il_baseline/summary/TEST/IL_BASE_S*.csv'),('RL','summary/TEST/BASE_S*.csv')]:
        rows=[]
        for i,f in enumerate(sorted(V2_RUN.glob(pattern))):
            g=pd.read_csv(f,dtype={'token':str})
            assert len(g)==len(commands) and set(g.token)==set(commands.index) and g.valid.all()
            rows.append(g.assign(seed=i,cmd=g.token.map(commands)))
        assert len(rows)==5
        out['ReCogDrive_'+name]=account(pd.concat(rows,ignore_index=True),2,weights)
    save(RECORD/'loss-budget.json',dict(version=NAME,acceptance_sha256=digest(RECORD/'ACCEPTED.json'),
        reference='100 points; each seed equally weighted, valid results only',method='1-M plus M*(1-weighted score); gate overlaps attributed in all permutation orders',metrics=out))
if __name__=='__main__':main()
