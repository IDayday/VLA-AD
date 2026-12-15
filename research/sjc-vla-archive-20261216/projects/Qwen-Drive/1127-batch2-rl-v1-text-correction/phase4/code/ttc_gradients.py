"""Identify the local translation, speed and heading changes that separate the ego from the actual TTC object."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import numpy as np
from state import DATA,WORK3,read,write,case
from boundary_search import geometry,engine

def separator(ego,other,origin,tangent,lag,speed):
    edges=np.concatenate([np.roll(ego,-1,axis=0)-ego,np.roll(other,-1,axis=0)-other])
    norms=np.linalg.norm(edges,axis=1);edges=edges[norms>1e-5]/norms[norms>1e-5,None]
    axes=np.column_stack((-edges[:,1],edges[:,0]));ea=ego@axes.T;ob=other@axes.T
    plus=ea.min(0)-ob.max(0);minus=ob.min(0)-ea.max(0)
    i=int(np.argmax(np.maximum(plus,minus)));normal=axes[i] if plus[i]>=minus[i] else -axes[i]
    eproj=ego@normal;support=ego[np.abs(eproj-np.min(eproj))<1e-5].mean(axis=0)
    # Under a small ego yaw change, both the projected travel and this supporting corner rotate about the current rear axle.
    lever=support-origin;left=np.array([-tangent[1],tangent[0]])
    deriv=[normal@tangent,normal@left,lag*(normal@tangent),normal@np.array([-lever[1],lever[0]])]
    return float(max(plus[i],minus[i])),[float(x) for x in deriv]
def trial(t):
    dest=DATA/'ttc-gradients'/f'{t}.json'
    if dest.exists():return read(dest)['status']
    diagfile=WORK3/'ttc'/f'{t}.json'
    if not diagfile.exists():write(dest,{'token':t,'status':'no_original_TTC_record'});return 'not_ttc'
    diag=read(diagfile);c=case(t);e=read(WORK3/'evidence'/t/'ready.json');eng=engine();cache,_,_=geometry(t)
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex as I
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    samp=TrajectorySampling(num_poses=8,interval_length=.5);output={}
    for k,d in diag['by_seed'].items():
        events=d['simulation']['events']
        if not events:continue
        val=pdm_score(cache,Trajectory(np.asarray(e['trajectories'][k]['submitted_trajectory']),samp),eng.sampling,eng.simulator,eng.scorer)
        assert abs(val.score-c['scores'][k]['score'])<1e-8
        sc=eng.scorer;captures=[]
        for x in events:
            i=x['proposal_step'];lag=x['projection_offset_s'];j=round(x['observation_time_s']*10)
            track=x['track_token'];obs=cache.observation[j]
            if track not in obs.tokens:continue
            pose=sc._states[1,i];speed=math.hypot(pose[I.VELOCITY_X],pose[I.VELOCITY_Y]);ang=pose[I.HEADING]
            u=np.array([np.cos(ang),np.sin(ang)]);ego=sc._ego_coords[1,i,:4,:]+speed*lag*u
            actor=np.asarray(obs[track].exterior.coords)[:-1,:2]
            gap,g=separator(ego,actor,pose[:2],u,lag,speed)
            if gap>.0002:continue
            captures.append(dict(actor=track,time_s=x['proposal_time_s'],projection_s=lag,gap_m=gap,gradient_forward_left_speed_yaw=g,
                                 speed_mps=speed,relative_actor=x['track_xy_at_projection_in_ego_pose_m']))
        if captures:output[k]=captures
    status='measured' if output else 'no_fixed_overlap'
    write(dest,{'token':t,'status':status,'by_seed':output,'interpretation':'First-order changes for the actual original TTC contact. Positive inner product increases signed separation locally.'})
    return status
def main():
    A=read(DATA/'accepted-pairs.json');roster=read(DATA/'roster.json')
    candidate=[t for t in roster if t not in A]
    with ProcessPoolExecutor(2) as pool:
        counts=Counter()
        for i,out in enumerate(pool.map(trial,candidate)):
            counts[out]+=1
            if i%50==0:print(i,counts,flush=True)
    print('complete',counts,flush=True)
if __name__=='__main__':main()
