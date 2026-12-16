from common import *
import common
def block(i):
 f=f'{i:05}.npz';dest=Z/'roll'/f;sl=slice(i,i+8)
 with np.load(D/'research_v23/pred'/f) as p:
  assert np.array_equal(tokens[sl],p['tokens']) and np.array_equal(logs[sl],p['logs'])
  plans=p['poses'];idx=p['scores'][:,0].argmax(1)
 if dest.exists():
  with np.load(dest) as z:
   assert np.array_equal(z['tokens'],tokens[sl]) and np.array_equal(z['poses'],plans) and np.isfinite(z['sim']).all()
   return len(plans),float(z['err']),len(plans)
 sims=[];times=[];orig=[];err=0
 for n,t in enumerate(tokens[sl]):
  m=loader.get_from_token(t);assert m.log_name==logs[i+n]
  e=m.ego_state;times.append(m.timepoint.time_s);orig.append(m.scene_type==api.SceneFrameType.ORIGINAL)
  ref=get_trajectory_as_array(m.trajectory,fut,e.time_point)
  poses=np.stack([ref]+[get_trajectory_as_array(transform_trajectory(Trajectory(p,sampling),e),fut,e.time_point) for p in plans[n]])
  y=common.sim.simulate_proposals(poses,e)
  assert y.shape==(65,41,11) and np.isfinite(y).all()
  if n==0:
   j=1+idx[n];single=common.sim.simulate_proposals(poses[[0,j]],e)
   err=float(np.max(abs(single[1]-y[j])));assert err<1e-9
  sims.append(y[1:])
 with dest.with_suffix('.tmp').open('wb') as fp:np.savez(fp,tokens=tokens[sl],poses=plans,sim=sims,times=times,orig=orig,err=err)
 dest.with_suffix('.tmp').replace(dest)
 return len(plans),err,0
if __name__=='__main__':
 guard=lock('roll')
 if (Z/'rolled.json').exists():sys.exit()
 now=time.monotonic();workers=44;n=old=0;err=0.
 with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork'),initializer=init) as pool:
  for a,b,c in batches(pool,block,range(0,N,8)):
   n+=a;old+=c;err=max(err,b)
   if n%400==0 or n==N:
    q=dict(scenes=n,max_error=err,workers=workers,utc=time.time(),seconds=time.monotonic()-now,reused=old,pid=os.getpid(),rev=rev)
    print(q,flush=True);save(Z/'roll_progress.json',q)
 assert n==N;save(Z/'rolled.json',q)
