"""Find coarse, comfortable reference maneuvers that survive small lateral and temporal deviations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import math,lzma,pickle
import numpy as np
from state import DATA,WORK3,read,write,case
from scoring import Scoring

@lru_cache(1)
def runtime():return Scoring()
def cumulative(raw):
    a=np.vstack((np.zeros((1,3)),np.asarray(raw)));s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1))]
    mask=np.r_[True,np.diff(s)>.001];return s[mask],a[mask],s[1:]
def speed_profile(v,name):
    t=np.arange(.05,4.001,.05)
    if name=='brake_to_stop':velocity=np.maximum(0.,v-2.4*t)
    elif name=='slow_for_clearance':velocity=np.maximum(min(v,1.),v-1.25*t)
    elif name=='hold_initial_pace':velocity=np.full_like(t,v)
    elif name=='ease_forward':velocity=v+.63*t
    elif name=='hold_then_move':
        if v>.5:return None
        velocity=np.maximum(0.,v-1.3*t)+.75*np.maximum(t-1.4,0.)
    else:raise ValueError(name)
    return (np.cumsum((velocity+np.r_[v,velocity[:-1]])*.025))[9::10]
def path_at(curve,dist,side):
    s,a,_=curve
    if len(s)<=1:return np.zeros((8,3)) if max(dist)<.015 else None
    if dist[-1]>s[-1]+.12:return None
    ds=np.minimum(dist,s[-1]);x=np.column_stack([np.interp(ds,s,a[:,i]) for i in (0,1)])
    yaw=np.interp(ds,s,np.unwrap(a[:,2]))
    u=np.clip(ds/8.,0,1);r=u**3*(10-15*u+6*u*u);dr=30*u*u*(1-u)**2/8.
    lateral=side*r;x+=lateral[:,None]*np.column_stack((-np.sin(yaw),np.cos(yaw)))
    return np.column_stack((x,(yaw+np.arctan(side*dr)+np.pi)%(2*np.pi)-np.pi))
def summary(plan):
    a=np.vstack((np.zeros((1,3)),plan));ds=np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1)
    return {'x_y_m_1_2_3_4s':np.round(a[2::2,:2],2).tolist(),'speed_mps_1_2_3_4s':np.round(ds[1::2]*2,2).tolist(),
            'heading_deg_1_2_3_4s':np.round(np.rad2deg(a[2::2,2]),1).tolist(),'distance4_m':round(float(ds.sum()),2)}
def trial(t):
    dest=DATA/'robust-behavior'/f'{t}.json'
    if dest.exists():return read(dest)['has_robust_reference']
    e=read(WORK3/'evidence'/t/'ready.json');c=case(t);eng=runtime()
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    with lzma.open(c['scoring']['cache_v1'],'rb') as stream:cache=pickle.load(stream)
    sampling=TrajectorySampling(num_poses=8,interval_length=.5);v0=math.hypot(*e['ego_velocity'][-1][:2])
    def metrics(plan):
        run=pdm_score(cache,Trajectory(plan,sampling),eng.sampling,eng.simulator,eng.scorer)
        return {k:float(v) for k,v in asdict(run).items()}
    def good(m):return m['score']>=.70 and m['comfort']==1 and m['no_at_fault_collisions']==1 and m['drivable_area_compliance']==1
    sources={k:v['submitted'] for k,v in e['training_references'].items()};sources['original_native']=e['trajectories']['20261122']['submitted_trajectory']
    candidates=[];tested=0;stress=0;buffered=0
    for source,raw in sources.items():
        curve=cumulative(raw)
        for strategy in ('brake_to_stop','slow_for_clearance','hold_initial_pace','ease_forward','hold_then_move','preserve_reference_pace'):
            dist=curve[2] if strategy=='preserve_reference_pace' else speed_profile(v0,strategy)
            if dist is None:continue
            for side in (0.,.42,-.42):
                plan=path_at(curve,dist,side)
                if plan is None or (np.max(dist)<1. and side):continue
                primary=metrics(plan);tested+=1
                if not good(primary):continue
                probes={};complete=True
                # Probe only neighboring spatial moves the actual vehicle could attain at that speed.
                for label,speed,offset in [('left',1.,.22),('right',1.,-.22),('earlier_progress',1.055,0.),('later_progress',.945,0.)]:
                    q=path_at(curve,dist*speed,side+offset)
                    if q is None:complete=False;break
                    m=metrics(q);stress+=1
                    probes[label]={'score':m['score'],'NC':m['no_at_fault_collisions'],'DAC':m['drivable_area_compliance'],'comfort':m['comfort'],
                        'max_submitted_xy_change_m':round(float(np.max(np.linalg.norm(q[:,:2]-plan[:,:2],axis=1))),4)}
                    if not good(m):complete=False;break
                if not complete:continue
                buffered+=1
                candidates.append({'source':source,'speed_strategy':strategy,'lateral_target_m':side,'metrics':primary,'probes':probes,
                    'min_score':min([primary['score']]+[x['score'] for x in probes.values()]),'official_submitted_reference':plan.tolist(),'result':summary(plan)})
    # Retain distinctive driving choices. The conservative reference is available even when a faster one scores higher.
    families={}
    for candidate in sorted(candidates,key=lambda x:(-x['min_score'],abs(x['lateral_target_m']),x['source']=='original_native')):
        fam=(candidate['speed_strategy'],np.sign(candidate['lateral_target_m']))
        families.setdefault(fam,candidate)
    keep=[]
    for candidate in families.values():
        xy=np.array(candidate['official_submitted_reference'])[:,:2]
        if all(np.max(np.linalg.norm(xy-np.array(x['official_submitted_reference'])[:,:2],axis=1))>.30 for x in keep):keep.append(candidate)
    write(dest,{'token':t,'has_robust_reference':bool(keep),'primary_reference_tests':tested,'stress_tests':stress,'robust_combinations':buffered,
                'original_velocity_mps':v0,'original_motion':summary(np.array(sources['original_native'])),'strategies':keep[:8]})
    return bool(keep)
def main():
    A=read(DATA/'accepted-pairs.json');pool=read(DATA/'response-envelope-index.json')['rows'];r=read(DATA/'roster.json')
    rows=[z for z in pool if z['token'] not in A]
    # Interleave authors and the unresolved types before spending the CPU budget on a single family.
    grouped={}
    for z in sorted(rows,key=lambda z:(-z['upper_mean'],z['token'])):grouped.setdefault((z['group'],min(2,z['n_seeds_ever_high'])),[]).append(z['token'])
    tasks=[]
    while any(grouped.values()):
        for ts in grouped.values():
            if ts:tasks.append(ts.pop(0))
    with ProcessPoolExecutor(2) as workers:
        count=0
        for i,result in enumerate(workers.map(trial,tasks),1):
            count+=result
            if i%10==0:print(i,count,flush=True)
    print('complete',len(tasks),count)
if __name__=='__main__':main()
