from common import *
import pickle
from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as cm
def trace(src,tag,plans,names,ix):
 pieces=[]
 for i in range(0,N,12):
  with (src/'score'/tag/f'{i:05}.pkl').open('rb') as f:
   p,r,_,_,version=pickle.load(f)
  assert rev==version and np.array_equal(r.token,np.repeat(tokens[i:i+12],len(names)))
  assert np.array_equal(p,plans[i:i+12]) and r.valid.all()
  pieces.append(np.stack(r.ego_simulated_states.values).reshape(len(p),len(names),41,11)[:,ix])
 return np.concatenate(pieces)
def main():
 target=sys.argv[1];assert target in ['32','33','34','36'];out=D/('research_v'+target)
 if (out/'rms.npz').exists():return
 assert read(out/'score/plans_complete.json')['n']==N
 with np.load(out/'plans.npz') as a:
  assert np.array_equal(a['tokens'],tokens)
  names=a['arms'].tolist()
  y=trace(out,'plans',a['poses'],names,list(range(len(names))))
 if (D/'research_v32/rms.npz').exists():
  with np.load(D/'research_v32/rms.npz') as b:
   assert np.array_equal(tokens,b['tokens']);ref=b['rms'][:,0:1]
  k=0
 else:
  with np.load(Z/'student.npz') as a:
   assert a['arms'][-1]=='learned_smooth' and np.array_equal(tokens,a['tokens'])
   y=np.concatenate([trace(Z,'student',a['poses'],a['arms'],[-1]),y],1)
  k=1
 with np.load(D/'navtest_v2_causal/causal.npz') as t:
  assert np.array_equal(t['tokens'],tokens)
  prev=t['prev'];times=t['times']
 ids=np.flatnonzero(prev>=0);assert len(ids)==10040
 steps=np.rint(10*(times[ids]-times[prev[ids]])).astype(int)
 keys=['acceleration','jerk','yaw_rate','yaw_accel']
 th=np.array([getattr(cm,key+'_threshold') for key in keys])
 vals=np.zeros((len(ids),y.shape[1],4))
 for h in np.unique(steps):
  valid=np.flatnonzero(steps==h);assert 1<=h<=6
  for j in range(0,len(valid),128):
   sl=valid[j:j+128];x=ids[sl]
   cur=y[x,:,:-h].reshape(-1,41-h,11);earlier=y[prev[x],:,h:].reshape(cur.shape)
   ts=np.arange(41-h)*.1
   a,b=[cm.extract_features(v,ts) for v in (cur,earlier)]
   vals[sl]=np.stack([cm.calculate_rms(a[m]-b[m]) for m in keys],1).reshape(len(sl),-1,4)
 if not k:vals=np.concatenate([ref,vals],1)
 names=['learned_smooth']+names
 for i,n in enumerate(names):
  frame=pd.read_csv((Z if i==0 else out)/'score'/f'{n}.csv',dtype={'token':str})
  assert np.array_equal(frame.token,tokens)
  assert np.array_equal((vals[:,i]<=th).all(-1),frame.two_frame_extended_comfort.to_numpy()[ids])
 with (out/'rms.tmp').open('wb') as f:np.savez_compressed(f,tokens=tokens,prev=prev,keys=keys,rms=vals,thresholds=th,arms=names)
 (out/'rms.tmp').replace(out/'rms.npz');print(names,(vals>th).sum(0))
if __name__=='__main__':main()
