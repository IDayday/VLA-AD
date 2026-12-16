"""Observed ego and frozen candidates only. Training partition only. No optimization."""
import itertools,sys,os,time,fcntl,json,lzma,pickle,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.qwen_drive_64.oracle import OfficialV1Oracle
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory,get_trajectory_as_array
Z=Path(__file__).resolve().parent;D=Z.parent;R=D/'research_v3';N=103288
sys.path.insert(0,str(D/'navtest'))
from profile_plan import profile
def save(f,obj):
 tmp=f.with_suffix('.next');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(f)
def init():
 global oracle
 oracle=OfficialV1Oracle()
def block(i):
 path=Z/'train'/f'{i:06}.npz'
 with np.load(D/'research_v15/labels'/path.name) as z:
  t,l=z['tokens'],z['logs'];assert np.array_equal(t,tokens[i:i+16]) and np.array_equal(l,logs[i:i+16]) and z['start']==i
  p=z['candidate_trajectories'][:,[0,6,7,8,9,10]]
 if path.exists():
  with np.load(path) as data:assert np.array_equal(data['tokens'],t) and np.array_equal(data['plans'][:,:6],p) and np.isfinite(data['states']).all()
  return len(t),True
 plans=[];states=[];initial=[]
 for j,x in enumerate(p):
  token,log,ts,src=rows[i+j]
  assert token==t[j] and log==l[j] and Path(src).parts[-4:]==(log,'unknown',token,'metric_cache.pkl')
  with lzma.open(src,'rb') as h:e=pickle.load(h).ego_state
  assert e.time_us==ts
  d=e.dynamic_car_state
  initial.append([d.rear_axle_velocity_2d.x,d.rear_axle_velocity_2d.y,d.rear_axle_acceleration_2d.x,d.rear_axle_acceleration_2d.y,d.angular_velocity,e.tire_steering_angle])
  full=np.concatenate([x,np.stack([profile(q,q)[0] for q in x])])
  assert np.array_equal(full[:6,-1],full[6:,-1])
  arr=np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(q.astype(float),oracle.trajectory_sampling),e),oracle.sampling,e.time_point) for q in full])
  results=oracle.simulator.simulate_proposals(arr,e)
  assert results.shape==(12,41,11) and np.isfinite(results).all()
  plans.append(full);states.append(results)
 assert np.isfinite(initial).all()
 with path.with_suffix('.tmp').open('wb') as f:np.savez(f,tokens=t,plans=plans,states=states,initial=initial)
 path.with_suffix('.tmp').replace(path)
 return len(t),False
if __name__=='__main__':
 with (Z/'roll.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.uname().nodename==os.environ['EVAL_HOST']
  assert json.load(open(R/'sources.json'))['denied_session_intersection']==0
  rows=list(map(json.loads,open(R/'inventory.jsonl')))
  q=np.load(D/'research_v6/source.npz')
  tokens=q['tokens'];logs=q['logs']
  assert len(set(tokens))==len(rows)==N and len(set(logs))==1192
  start=time.monotonic();n=reuse=0
  with ProcessPoolExecutor(max_workers=34,mp_context=mp.get_context('fork'),initializer=init) as pool:
   for count,existing in itertools.chain.from_iterable(pool.map(block,range(base,min(base+8192,N),16)) for base in range(0,N,8192)):
    n+=count;reuse+=existing*count
    if n%1600==0 or n==N:
     data=dict(utc=time.time(),host=os.uname().nodename,pid=os.getpid(),workers=34,scenes=n,reused=reuse,seconds=time.monotonic()-start,source='Navtrain only',optimizer_steps=0)
     print(data,flush=True);save(Z/'roll_progress.json',data)
  assert n==N
  save(Z/'rolled.json',data)
