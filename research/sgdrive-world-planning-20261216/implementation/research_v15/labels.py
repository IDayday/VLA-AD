"""Stream full training-only candidate blocks to the previously checked v1 evaluator."""
import os,sys,time,json
from pathlib import Path
Z=Path(__file__).resolve().parent
D=Z.parent
sys.path.insert(0,str(D/'research_v3'))
import labels as original
import numpy as np
# Original loader and metric-cache bindings stay under v3. All receipts and scores go to v15.
def init():
 original.ROOT=D/'research_v3'
 try:meta=original_init()
 finally:original.ROOT=Z
 assert meta['sources']['denied_session_intersection']==0
 meta.update(k=11,center=None,tag='SGDrive RL and two five-mode refiners, independent full-reference v1 PDMS',
  candidate_trajectories='float32 [B,11,8,3]',official_total='float32 [B,11]',official_components='float32 [B,11,6]',
  corners='uint8 [B,11,8], nominal inside corner count, divide by 4',encoding=str(Z/'bank'),
  order=['raw','imitate 1:6','reward 6:11'],generation=str(D/'scripts/refiner_fit.py'),refiner=str(Z/'heads.pt'))
 return meta
def candidates(i):
 rows=original.rows[i:i+16];n=len(rows)
 with np.load(Z/'bank'/f'{i:06}.npz') as f:
  assert f['start']==i and f['tokens'].tolist()==[a[0] for a in rows]
  x=f['poses']
  assert x.shape==(n,11,8,3) and x.dtype==np.float32 and np.isfinite(x).all()
  return dict(start=np.int64(i),tokens=f['tokens'],logs=np.array([a[1] for a in rows]),timestamps=np.array([a[2] for a in rows],np.int64),components=np.array(original.COMPONENTS),candidate_trajectories=x)
def preflight(pool):
 while not (Z/'parity_rows.json').exists():time.sleep(3)
 parity=original.read(Z/'parity_rows.json')
 while not all((Z/'bank'/f'{j//16*16:06}.npz').is_file() for j in parity):
  if (Z/'encoded.json').exists():raise ValueError('missing parity blocks')
  time.sleep(3)
 result=list(pool.map(original.equivalence,parity))
 assert {r['source'] for r in result}==set(original.read(D/'research_v3/sources.json')['cache_roots'])
 original.atomic(Z/'equivalence.json',dict(state='passed',utc=original.now(),scenes=len(result),candidate_slots=len(result)*11,
  exact_float32_equality=True,reference='OfficialV1Oracle.score',optimized='FastIndependentOracle.score',rows=result))
 print('Parity passed',len(result)*11,flush=True)
if __name__=='__main__':
 import fcntl,traceback
 original_init=original.initialize
 original.initialize=init;original.preflight=preflight;original.candidates=candidates
 original.K=11;original.W=32;original.ROOT=Z;original.DEST=Z/'labels';original.TRAIN=Z
 # Use the existing controller with the new upstream block location and suffix.
 import inspect
 source=inspect.getsource(original.score_all)
 assert source.count("(TRAIN/'train').glob('*.pt')")==1
 source=source.replace("(TRAIN/'train').glob('*.pt')","(TRAIN/'bank').glob('*.npz')")
 exec(compile(source,str(Z/'labels.py')+':stream','exec'),original.__dict__)
 with (Z/'label.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:original.score_all()
  except BaseException:
   original.atomic(Z/'progress.json',dict(state='failed',pid=os.getpid(),utc=original.now(),error=traceback.format_exc()))
   raise
