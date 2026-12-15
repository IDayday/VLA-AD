"""Offline experiments isolating along-path and lateral changes toward a validated driving reference.

These plans guide text generation only. They never enter the acceptance queue.
"""
import lzma
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from dataclasses import asdict
import numpy as np
from state import DATA,WORK3,read,write,case,SEEDS
from criteria import evaluate
from reference_feedback import reference_for
from scoring import Scoring
from summary import allowed_review_option

@lru_cache(maxsize=1)
def engine():return Scoring()

def run(t):
    dest=DATA/'reference-tests'/f'{t}.json'
    review=read(Path(read(DATA/'roster.json')[t]['prior_review']))
    if dest.exists():
        prior=read(dest)
        path=prior.get('parent')
        if not path or path=='original' or allowed_review_option({'format':'v3','path':path,**read(Path(path)/'decision.json')},review):return
    c=case(t); e=read(WORK3/'evidence'/t/'ready.json')
    name,ref=reference_for(e)
    if ref is None:
        write(dest,{'token':t,'status':'no_validated_reference'});return
    eng=engine()
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    with lzma.open(c['scoring']['cache_v1'],'rb') as f:cache=pickle.load(f)
    sampling=TrajectorySampling(num_poses=8,interval_length=.5)
    def score(x):
        r=pdm_score(cache,Trajectory(x,sampling),eng.sampling,eng.simulator,eng.scorer)
        return {k:float(v) for k,v in asdict(r).items()}
    refplan=np.asarray(ref['submitted']); refscore=score(refplan)
    assert abs(refscore['score']-ref['metrics']['score'])<1e-8
    best=0.;parent=None
    for p in sorted((WORK3/'jobs'/t).glob('*/decision.json')):
        d=read(p)
        if d['safe'] and d['mean']>best and allowed_review_option({'format':'v3','path':str(p.parent),**d},review):
            parent=p.parent;best=d['mean']
    if parent is None or best<np.mean([v['score'] for v in c['scores'].values()])+1e-9:
        parent=None;plans={s:e['trajectories'][str(s)]['submitted_trajectory'] for s in SEEDS}
    else:plans={s:v['submitted_trajectory'] for s,v in ((int(k),v) for k,v in read(parent/'inference.json')['runs'].items())}
    perturbations={};trials=[]; anchor_data={}
    for seed,vals in plans.items():
        base=np.asarray(vals);angles=base[:,2]
        along=np.column_stack((np.cos(angles),np.sin(angles)))
        left=np.column_stack((-np.sin(angles),np.cos(angles)))
        delta=refplan[:,:2]-base[:,:2]
        longitudinal=(delta*along).sum(1);lateral=(delta*left).sum(1)
        yaw=(refplan[:,2]-angles+np.pi)%(2*np.pi)-np.pi
        perturbations[seed]=(base,along*longitudinal[:,None],left*lateral[:,None],yaw)
        anchor_data[str(seed)]={'longitudinal_to_ref_m':longitudinal.tolist(),'left_to_ref_m':lateral.tolist(),'yaw_to_ref_rad':yaw.tolist()}
    # Official PDM scoring is paired separately with its reference on every trial.
    for a,b in ((0,0),(.125,0),(0,.125),(.125,.125),(.35,0),(0,.35),(.35,.35),(.7,0),(0,.7),(.7,.7),(1,0),(0,1),(1,1)):
        sub={};amplitudes=[]
        for s,(base,along,left,yaw) in perturbations.items():
            dxy=a*along+b*left
            plan=np.column_stack((base[:,:2]+dxy,base[:,2]+b*yaw))
            if a==b==1:plan=refplan
            if a==b==0:plan=base
            sub[str(s)]=score(plan)
            amplitudes.extend(np.linalg.norm(dxy,axis=1).tolist())
        v=evaluate(sub,c['scores'])
        trials.append({'longitudinal_fraction':a,'lateral_and_yaw_fraction':b,'mean_xy_displacement_m':float(np.mean(amplitudes)),
                       'score':v['mean'],'n_seeds_70':v['above70'],'passes_offline':v['accepted'],
                       'seed_scores':{k:r['score'] for k,r in sub.items()}})
    assert trials[-1]['passes_offline']
    winner=min((u for u in trials if u['passes_offline']),key=lambda u:u['mean_xy_displacement_m'])
    write(dest,{'token':t,'status':'validated','reference':name,'parent':str(parent) if parent else 'original','closest_tested_passing':winner,
                'directions_at_submission_times':anchor_data,'trials':trials})
if __name__=='__main__':
    roster=read(DATA/'roster.json');order=sorted(roster,key=lambda t:(-roster[t]['best_safe_mean'],t))
    with ProcessPoolExecutor(5) as ex:
        for i,_ in enumerate(ex.map(run,order)):
            if i%25==0:print(i,flush=True)
