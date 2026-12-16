"""Compact replay with paired cluster intervals. All comparisons use exactly the same tokens."""
import csv,json,numpy as np
from pathlib import Path
Z=Path(__file__).resolve().parent;D=Z.parent
def read(p):return json.loads(p.read_text())
def verify(src):
 with np.load(Z/'student.npz') as f:
  t,l=f['tokens'],f['logs']
  assert len(t)==len(set(t))==12146 and len(set(l))==136
  with np.load(D/'navtest_v2_causal/causal.npz') as z,np.load(D/'navtest_v2_learned/choices.npz') as u:
   assert np.array_equal(t,z['tokens']) and np.array_equal(l,z['logs']) and np.array_equal(t,u['tokens'])
   p=z['plans'];i=np.arange(len(t));idx=z['ids']
   sel=np.stack([p[:,0],p[:,6],p[i,idx[:,0]],p[i,idx[:,4]],p[i,u['ids'][:,3]+6]],1)
   assert f['arms'].tolist()==['rl','linear_speed','late','outcome6','learned_smooth'] and np.array_equal(f['poses'],sel)
   prev=z['prev']
 if src=='student':return t,l
 with np.load(Z/'reference.npz') as d:
  assert np.array_equal(t,d['tokens']) and np.array_equal(l,d['logs']) and np.array_equal(d['prev'],prev)
  a=d['world_score'].astype(float);b=d['world_on_six'].astype(float);z=-np.logaddexp(0.,-d['components'].astype(float))
  c=z[:,:,:3]@np.array([10.,13.,6.])+np.log(np.exp(z[:,:,3:])@np.array([14.,15.,2.1]))
  ids=np.stack([a.argmax(1),(a+np.log(.01+.99*d['passed'])).argmax(1),b.argmax(1),c.argmax(1),(.5*(b+c)).argmax(1)],1)
  assert np.array_equal(d['ids'],ids)
  selected=np.stack([v[i,ids[:,j]] for j,v in enumerate([d['world_poses']]*2+[p[:,:6]]*3)],1)
  assert np.array_equal(selected,d['poses'])
  with open(Z/'score/world_inertia.csv') as f:
   vals=np.array([float(r['two_frame_extended_comfort'] or -1) for r in csv.DictReader(f)])
  assert np.array_equal(np.nan_to_num(vals,nan=-1),np.where(prev<0,-1,d['passed'][i,ids[:,1]].astype(int)))
 return t,l
def compute(ref=True):
 t,l=verify('reference' if ref else 'student')
 g,j,n=np.unique(l,return_inverse=True,return_counts=True)
 draws=np.random.default_rng(42).integers(len(n),size=(10000,len(n)))
 w=np.zeros((len(draws),len(n)));np.add.at(w,(np.arange(len(draws))[:,None],draws),1)
 w/=(w@n)[:,None]
 labels=['score','no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound','lane_keeping','history_comfort','two_frame_extended_comfort']
 arms={};s={};bs={}
 for src in (['student','reference'] if ref else ['student']):
  q=read(Z/f'score/{src}_complete.json')
  assert q['version']=='359c7f72304bfa8273e754224a213d3751bd2340' and q['traffic']=='non_reactive' and q['n']==12146
  for k in q['arms']:
   with open(Z/f'score/{k}.csv') as f:rows=list(csv.DictReader(f))
   assert np.array_equal(t,[x['token'] for x in rows]) and np.array_equal(l,[x['log_name'] for x in rows])
   assert all(r['valid']=='True' for r in rows)
   v=np.asarray([[float(x[m] or 'nan') for m in labels] for x in rows])*100
   assert np.isfinite(v[:,:-1]).all() and np.isfinite(v[:,-1]).sum()==10040 and v[:,0].min()>=0 and v[:,0].max()<=100+1e-9
   s[k]=v[:,0];assert abs(s[k].mean()-q['scores'][k])<1e-7
   bs[k]=w@np.bincount(j,weights=s[k])
   arms[k]=dict(means=dict(zip(labels,np.nanmean(v,0))),zero=int((s[k]==0).sum()))
 pairs={}
 tests=[('late','rl'),('outcome6','rl'),('learned_smooth','rl'),('learned_smooth','linear_speed'),('learned_smooth','late')]
 if ref:tests+=[('world','rl'),('world_inertia','world'),('world_inertia','learned_smooth'),('world','world_on_six'),('world_on_six','components'),('components','late'),('mix','components'),('mix','world_on_six'),('components','learned_smooth')]
 for a,b in tests:
  pairs[a+'_vs_'+b]=dict(delta=[(s[a]-s[b]).mean(),*np.percentile(bs[a]-bs[b],[2.5,97.5])],rescued=int(((s[a]>0)&(s[b]==0)).sum()),broken=int(((s[a]==0)&(s[b]>0)).sum()))
 return dict(scenes=len(t),groups=len(n),seed=42,draws=len(draws),arms=arms,pairs=pairs)
if __name__=='__main__':
 import sys
 ref='student' not in sys.argv
 v=compute(ref);out=Z/('comparison.json' if ref else 'student_result.json')
 temp=out.with_suffix('.next');temp.write_text(json.dumps(v,allow_nan=False,indent=2));temp.replace(out)
 print({k:a['means']['score'] for k,a in v['arms'].items()})
