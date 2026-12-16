from common import *
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from concurrent.futures import ThreadPoolExecutor
W=D/'research_v38';sys.path.insert(0,str(W))
sys.path.insert(0,str(D/'research_v35'))
from fusion import prior
arms=['sg_frame','world_last','sg_last']
def load(i):
 with np.load(Z/'roll'/f'{i:05}.npz') as r:
  sl=slice(i,i+8)
  assert np.array_equal(tokens[sl],r['tokens']) and np.array_equal(plans[sl],r['poses'])
  return r['times'],r['sim']
def run(log):
 rows=[];old={}
 ix=np.flatnonzero(logs==log)
 for i in ix[np.argsort(times[ix],kind='stable')]:
  j=prev[i];flags=np.zeros((3,64),bool)
  if j>=0:
   assert j in old
   n=round((times[i]-times[j])/.1);assert 1<=n<=6
   prev_ids,idx=np.unique(base[j],return_inverse=True)
   for u in range(len(prev_ids)):
    a=states[i,:,:-n];b=states[j,prev_ids[u],n:]
    flags[idx==u]=ec(a,np.tile(b[None],(64,1,1)),np.arange(a.shape[1])*.1)
  flags[0]=False
  picks=(s[i]+np.log(.01+.99*flags)).argmax(1)
  old[i]=picks;rows.append((i,picks,flags))
 return rows
if __name__=='__main__':
 lockfile=lock('memory')
 if (W/'sealed.json').exists():sys.exit()
 tic=time.monotonic();width=get_pacifica_parameters().width
 with np.load(Z/'reference.npz') as a,np.load(Z/'student.npz') as b:
  for f in (a,b):assert np.array_equal(tokens,f['tokens']) and np.array_equal(logs,f['logs'])
  assert b['arms'][0]=='rl' and b['arms'][-1]=='learned_smooth'
  plans=a['world_poses'];prev=a['prev']
  world=a['world_score'].astype(float)
  sg=world+prior(plans,b['poses'][:,0],width)
  s=np.stack([sg,world,sg],1);base=s.argmax(2)
 assert np.isfinite(s).all() and s.shape==(N,3,64)
 with ThreadPoolExecutor(8) as pool:times,states=[np.concatenate(x) for x in zip(*pool.map(load,range(0,N,8)))]
 assert states.shape==(N,64,41,11)
 ids=np.full((N,3),-1);passed=np.zeros((N,3,64),bool)
 with ProcessPoolExecutor(22,mp_context=mp.get_context('fork')) as pool:
  for part in pool.map(run,np.unique(logs)):
   for i,v,b in part:assert (ids[i]==-1).all();ids[i]=v;passed[i]=b
 assert ids.min()>=0 and np.array_equal(ids,(s+np.log(.01+.99*passed)).argmax(2))
 y=plans[np.arange(N)[:,None],ids]
 with (W/'plans.tmp').open('wb') as f:np.savez_compressed(f,tokens=tokens,logs=logs,poses=y,arms=arms,ids=ids,passed=passed)
 (W/'plans.tmp').replace(W/'plans.npz')
 save(W/'sealed.json',dict(n=N,seconds=time.monotonic()-tic,width=width,arms=arms,observed=time.time(),cmd=sys.argv,training=False))
