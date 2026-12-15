"""Offline test of early versus late longitudinal and steering corrections on an actual submitted plan."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import math,lzma,pickle
import numpy as np
from state import DATA,WORK3,case,read,write,SEEDS
from criteria import evaluate
from scoring import Scoring
@lru_cache(maxsize=1)
def engine():return Scoring()

def timing(t,kind):
    if kind=='early':return np.sin(np.pi*np.clip(t/2,0,1))**2
    if kind=='late':return np.sin(np.pi*np.clip((t-1.5)/2.5,0,1))**2
    if kind=='carry':return np.sin(np.pi*np.clip(t/6,0,1))**2
    if kind=='s_bend':return np.sin(2*np.pi*t/4)*np.sin(np.pi*t/4)
    raise ValueError(kind)

def adjust(traj,yaw_deg,when,speed,end_speed):
    base=np.vstack((np.zeros((1,3)),np.asarray(traj)))
    time=np.arange(9)*.5;middle=(time[1:]+time[:-1])/2
    # Perturb the heading smoothly, rotating each local displacement, with the original starting pose.
    dxy=np.diff(base[:,:2],axis=0)
    ds=np.linalg.norm(dxy,axis=1)
    requested=np.deg2rad(yaw_deg)*timing(time,when)
    offset=np.zeros_like(requested)
    for i,length in enumerate(ds,1):
        offset[i]=offset[i-1]+np.clip(requested[i]-offset[i-1],-.12*length,.12*length)
    angle=.5*(offset[1:]+offset[:-1])
    speed_ramp=(3*np.clip(middle/2.,0,1)**2-2*np.clip(middle/2.,0,1)**3)
    if end_speed=='late':speed_ramp=(3*np.clip((middle-1.5)/2.,0,1)**2-2*np.clip((middle-1.5)/2.,0,1)**3)
    vec=np.column_stack((dxy[:,0]*np.cos(angle)-dxy[:,1]*np.sin(angle),dxy[:,0]*np.sin(angle)+dxy[:,1]*np.cos(angle)))
    xy=np.cumsum(vec*(1+speed*speed_ramp[:,None]),axis=0)
    yaw=(base[1:,2]+offset[1:]+np.pi)%(2*np.pi)-np.pi
    return np.column_stack((xy,yaw))

def trial(t):
    dest=DATA/'control-tests'/f'{t}.json'
    if dest.exists() and read(dest).get('curvature_bounded'):return
    st=read(DATA/'ledger-state.json')
    pool=[(z['mean'],k) for k,z in st['runs'].items() if k.startswith(t+'/') and z['safe'] and
          st['audit'].get(k,{}).get('verdict')!='exclude' and st['audit'].get(k,{}).get('execution_alignment') not in ('opposed','uncertain')]
    if not pool:return
    best,k=max(pool);parent=DATA/'jobs'/k
    eng=engine()
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    c=case(t); sampling=TrajectorySampling(num_poses=8,interval_length=.5)
    with lzma.open(c['scoring']['cache_v1'],'rb') as stream:cache=pickle.load(stream)
    plans={k:np.array(r['submitted_trajectory']) for k,r in read(parent/'inference.json')['runs'].items()}
    decision=read(parent/'decision.json');results=[]
    def run(angle,when,speed,time):
        scores={};ds=[]
        for k,x in plans.items():
            arr=adjust(x,angle,when,speed,time) if angle!=0 or speed!=0 else x
            ds.extend(np.linalg.norm(arr[:,:2]-x[:,:2],axis=1).tolist())
            scores[k]={i:float(v) for i,v in asdict(pdm_score(cache,Trajectory(arr,sampling),eng.sampling,eng.simulator,eng.scorer)).items()}
        d=evaluate(scores,c['scores'])
        results.append(dict(steering_offset_deg=angle,steering_window=when,speed_fraction=speed,speed_onset=time,average_xy_m=float(np.mean(ds)),
                    accepted=d['accepted'],safe=d['safe'],mean=d['mean'],scores={k:r['score'] for k,r in scores.items()},
                    comfort={k:r['comfort'] for k,r in scores.items()}))
    run(0,'early',0,'early')
    assert abs(results[0]['mean']-decision['mean'])<1e-10 and results[0]['scores']=={k:v['score'] for k,v in decision['scores'].items()}
    for when in ('early','late','carry','s_bend'):
        for deg in (.6,-.6,1.8,-1.8,4,-4):run(deg,when,0,'early')
    for speed in (-.04,.04,-.15,.15,-.40):
        for onset in ('early','late'):run(0,'early',speed,onset)
    if not any(z['accepted'] for z in results):
        for speed in (-.18,.12):
            for a in (-2,2):
                for when in ('early','late'):run(a,when,speed,'early')
    wins=sorted([z for z in results[1:] if z['accepted']],key=lambda z:(min(z['comfort'].values())<1,z['average_xy_m']))
    write(dest,dict(token=t,parent=str(parent),curvature_bounded=True,parent_text=decision['style']['corrected'],control_units='heading positive left in degrees, changed only with driven distance; speed fraction of same parent step, ramped smoothly; early 0–2s, late 1.5–4s',
                  repair=wins[0] if wins else None,alternatives=wins[:5],trials=results))
if __name__=='__main__':
    z=read(DATA/'accepted-pairs.json');r=read(DATA/'roster.json');ordered=sorted(set(r)-set(z),key=lambda t:(-r[t]['best_safe_mean'],t))
    with ProcessPoolExecutor(3) as ex:
        for i,_ in enumerate(ex.map(trial,ordered)):
            if i%20==0:print(i,flush=True)
