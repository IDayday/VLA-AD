"""V1 controller states + V2 overlap metric. Only Navtrain used."""
from pathlib import Path
import numpy as np,sys,time,os,json,fcntl
from concurrent.futures import ThreadPoolExecutor
from tools.qwen_drive_64 import score_navtest_v2 as v
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort as ec
Z=Path(__file__).resolve().parent;D=Z.parent;N=103288
def save(f,d):
 t=f.with_suffix('.next');t.write_text(json.dumps(d,indent=2));t.replace(f)
def get(i):
 path=Z/'train'/f'{i:06}.npz'
 while not path.exists():
  if not Path('/proc',str(int(os.environ['ROLLOUT_PID']))).is_dir() and not (Z/'rolled.json').is_file():raise RuntimeError(f'Missing train rollout {i}')
  time.sleep(5)
 with np.load(path) as z:
  assert np.array_equal(z['tokens'],tokens[i:i+16])
  return z['plans'],z['initial'][:,:4],z['states']
def build(i):
 p=Z/'labels'/f'{i:06}.npz'
 n=min(N-i,256);mask=ok[i:i+n]
 if not p.is_file():
  pieces=[get(j) for j in range(i,i+n,16)]
  x,e,a=[np.concatenate(q) for q in zip(*pieces)]
  assert np.array_equal(e,a[:,0,0,3:7])
  b=np.concatenate([get(i-16)[2][-1:] if i else a[:1],a[:-1]],0)
  y=np.zeros((n,2,6,6),bool)
  for j in range(0,n,16):
   part=slice(j,j+16)
   for k in range(2):
    z=slice(k*6,k*6+6)
    now=np.tile(a[part,z,:-5],(1,6,1,1))
    past=np.repeat(b[part,z,5:],6,axis=1)
    y[part,k]=ec(now.reshape(-1,36,11),past.reshape(-1,36,11),np.arange(36)*.1).reshape(-1,6,6)
  y[~mask]=False
  with p.with_suffix('.tmp').open('wb') as f:np.savez(f,tokens=tokens[i:i+n],plans=x,initial=e.astype('f'),compat=y,valid=mask)
  p.with_suffix('.tmp').replace(p)
 with np.load(p) as z:
  assert np.array_equal(mask,z['valid']) and np.array_equal(z['tokens'],tokens[i:i+n]) and np.isfinite(z['initial']).all()
  return n,int(mask.sum()),z['compat'].sum((0,2,3))
if __name__=='__main__':
 with (Z/'transition.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  q=np.load(D/'research_v6/source.npz');tokens=q['tokens'];logs=q['logs'];j=q['prev'];ds=q['ds']
  ok=(j>=0)&(abs(ds[:,:7]-ds[j,1:]).max(1)<.02);idx=np.flatnonzero(ok)
  assert len(tokens)==N and len(idx)==85216 and np.array_equal(j[idx],idx-1) and np.array_equal(logs[idx],logs[idx-1])
  times=np.array([json.loads(s)[2] for s in open(D/'research_v3/inventory.jsonl')])
  assert np.all(np.rint((times[idx]-times[idx-1])/1.e5)==5)
  start=time.monotonic();n=good=0;counts=np.zeros(2,dtype=int)
  with ThreadPoolExecutor(6) as pool:
   for b,k,h in pool.map(build,range(0,N,256)):
    n+=b;good+=k;counts+=h
    if n%2048==0 or n==N:
     rec=dict(scenes=n,valid_pairs=good,examples_per_bank=good*36,passes=counts.tolist(),elapsed=time.monotonic()-start,utc=time.time(),pid=os.getpid(),labels='overlap at 0.5s (v1 controller, v2 comfort definition)',source='navtrain')
     save(Z/'transition_progress.json',rec);print(rec,flush=True)
  assert good==85216 and n==N
  save(Z/'targets.json',rec)
