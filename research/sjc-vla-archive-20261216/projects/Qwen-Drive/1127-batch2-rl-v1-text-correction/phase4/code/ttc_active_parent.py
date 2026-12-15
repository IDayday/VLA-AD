"""Re-identify the actual TTC object and escape direction after a promising measured text intervention."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import math
import numpy as np
from state import DATA,WORK3,read,write,case
from pooled_motion import motion
from ttc_gradients import separator
from boundary_search import engine,geometry
from ttc_diagnostic import TTCRecorder
def at(t,g):
    out=np.zeros((4,4));n=min(4.,max(0.,t));i=int(n)
    if i:out[i-1]+=np.asarray(g)*(1-n+i)
    if i<4:out[i]+=np.asarray(g)*(n-i)
    return out.flatten()
@lru_cache(1)
def recorder():return TTCRecorder(engine().scorer)
def one(t):
    dest=DATA/'ttc-active-parent'/f'{t}.json'
    if dest.exists():return read(dest)['status']
    dbg=read(DATA/'ttc-gradients'/f'{t}.json');z=read(DATA/'pooled-motion'/f'{t}.json')
    W=[];gap=[]
    for k,arr in dbg.get('by_seed',{}).items():
        for event in arr:
            if event['time_s']<.3:continue
            W.append(at(event['time_s'],event['gradient_forward_left_speed_yaw']));gap.append(event['gap_m'])
    if not W:return 'no_direction'
    W=np.array(W);gap=np.array(gap);scale=np.maximum(.03,np.abs(gap))
    ranked=sorted([(float(np.min((gap+W@np.asarray(o['y']).flatten())/scale)),text,o) for text,o in z['rows'].items()],key=lambda x:-x[0])
    chosen=[]
    for estimated,txt,o in ranked:
        p=Path(o['path']);d=read(p/'decision.json')
        if not d['safe'] or d['accepted']:continue
        a=DATA/'audit'/t/f'{p.name}.json'
        if DATA in p.parents and a.exists() and read(a)['verdict']=='exclude':continue
        if not any(v['score']<.7 and v['time_to_collision_within_bound']<1 for v in d['scores'].values()):continue
        chosen.append((p,d,estimated,txt));break
    if not chosen:write(dest,{'status':'no_candidate','token':t});return 'no_candidate'
    p,d,estimated,txt=chosen[0];eng=engine();record=recorder();cache,_,_=geometry(t)
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex as I
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    raw=read(p/'inference.json')['runs'];sim=read(p/'scoring.json');base=read(WORK3/'evidence'/t/'ready.json')['trajectories'];samples=TrajectorySampling(num_poses=8,interval_length=.5)
    out={}
    for k,metric in d['scores'].items():
        if metric['score']>=.7 or metric['time_to_collision_within_bound']==1:continue
        with patch.object(eng.scorer,'_calculate_ttc',record.run):
            score=pdm_score(cache,Trajectory(np.array(raw[k]['submitted_trajectory']),samples),eng.sampling,eng.simulator,eng.scorer)
            trace=record.result()
        assert abs(score.score-metric['score'])<1e-7
        events=[]
        for e in trace['events']:
            step=e['proposal_step'];lag=e['projection_offset_s'];obs=cache.observation[round(e['observation_time_s']*10)]
            tr=e['track_token'];state=eng.scorer._states[1,step];u=np.array([np.cos(state[I.HEADING]),np.sin(state[I.HEADING])])
            v=math.hypot(state[I.VELOCITY_X],state[I.VELOCITY_Y]);ego=eng.scorer._ego_coords[1,step,:4]+lag*v*u
            polygon=np.asarray(obs[tr].exterior.coords)[:-1,:2];g,deriv=separator(ego,polygon,state[:2],u,lag,v)
            if g>.0002:continue
            events.append(dict(actor=tr,time_s=e['proposal_time_s'],projection_s=lag,gap_m=g,gradient_forward_left_speed_yaw=deriv,relative_actor=e['track_xy_at_projection_in_ego_pose_m']))
        if events:out[k]={'events':events,'actual_delta_at_1_2_3_4s':motion(sim[k],base[k]).tolist()}
    result='measured' if out else 'no_fixed_overlap'
    write(dest,dict(token=t,status=result,parent=str(p),parent_text=txt,parent_seed_scores={k:v['score'] for k,v in d['scores'].items()},
                    by_seed=out,old_original_objects={k:sorted(set(x['actor'] for x in a)) for k,a in dbg['by_seed'].items()}))
    return result
def main():
    A=read(DATA/'accepted-pairs.json');tasks=[f.stem for f in (DATA/'ttc-gradients').glob('*.json') if f.stem not in A and read(f)['status']=='measured' and (DATA/'pooled-motion'/f.name).exists()]
    with ProcessPoolExecutor(2) as io:
        counts=Counter()
        for i,v in enumerate(io.map(one,tasks),1):
            counts[v]+=1
            if i%35==0:print(i,counts,flush=True)
    print('complete',counts,flush=True)
if __name__=='__main__':main()
