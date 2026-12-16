"""Reconstruct selected indices before opening metric CSVs. Paired full-set log bootstrap."""
from pathlib import Path
import numpy as np,json,sys,csv
Z=Path(__file__).resolve().parent;D=Z.parent;W=D/'research_v28'
sys.path.insert(0,str(Z))
from corridor_rule import scores, arms
def read(p):return json.loads(p.read_text())
def compute():
 with np.load(W/'reference.npz') as a,np.load(W/'student.npz') as b,np.load(Z/'predicted.npz') as c,np.load(Z/'routes.npz') as h,np.load(Z/'plans.npz') as d:
  t,l=a['tokens'],a['logs'];prev=a['prev'];ok=prev>=0
  assert len(t)==len(set(t))==12146 and ok.sum()==10040
  for f in (b,d):assert np.array_equal(f['tokens'],t) and np.array_equal(f['logs'],l)
  y=a['world_poses'];assert d['arms'].tolist()==arms
  assert np.array_equal(t,c['tokens']) and np.array_equal(t,h['tokens']) and np.array_equal(h['routes'][:,2],b['poses'][:,0]) and c['arms'].tolist()==arms
  s=scores(y,a['world_score'],c['prob'],h['routes'],read(Z/'sealed.json')['width'])
  passes=d['passed'];assert not passes[~ok].any()
  ids=(s+np.log(.01+.99*passes)).argmax(2)
  assert np.array_equal(ids,d['ids']) and np.array_equal(d['poses'],y[np.arange(len(t))[:,None],ids])
  actual=np.take_along_axis(passes,ids[...,None],axis=-1).squeeze(2)
  base=a['ids'][:,1]
 _,ind,n=np.unique(l,return_inverse=True,return_counts=True);assert len(n)==136
 draws=np.random.default_rng(42).integers(len(n),size=(10000,len(n)))
 w=np.zeros((len(draws),len(n)));np.add.at(w,(np.arange(len(draws))[:,None],draws),1)
 metrics=['score','no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound','lane_keeping','history_comfort','two_frame_extended_comfort']
 data={};results={};tests={}
 for j,k in enumerate(['world_inertia',*arms,'sg_intent']):
  root=D/'research_v35' if j==5 else Z if j else W
  complete=read(root/'score'/('plans_complete.json' if j else 'reference_complete.json'))
  assert complete['n']==12146 and complete['traffic']=='non_reactive' and complete['version']=='359c7f72304bfa8273e754224a213d3751bd2340'
  with (root/'score'/f'{k}.csv').open() as f:rows=list(csv.DictReader(f))
  assert np.array_equal(t,[r['token'] for r in rows]) and np.array_equal(l,[r['log_name'] for r in rows]) and all(r['valid']=='True' for r in rows)
  vals=np.array([[float(r[h] or 'nan') for h in metrics] for r in rows])*100
  assert np.isfinite(vals[:,:-1]).all() and np.array_equal(np.isfinite(vals[:,-1]),ok)
  if 0<j<5:assert np.array_equal(actual[ok,j-1]*100,vals[ok,-1])
  assert abs(vals[:,0].mean()-complete['scores'][k])<1.e-7
  data[k]=vals
  results[k]=dict(means=dict(zip(metrics,np.nanmean(vals,axis=0))),changed=int((ids[:,j-1]!=base).sum()) if 0<j<5 else (int((np.load(root/'plans.npz')['ids'][:,2]!=base).sum()) if j==5 else 0))
 for x,y1 in [(a,'world_inertia') for a in arms]+[(a,'sg_intent') for a in arms]+list(zip(arms[1:],arms)):
  a,b=data[x],data[y1];z=a-b;deltas={}
  for j,m in enumerate(metrics):
   i=np.isfinite(z[:,j]);v=z[i,j]
   bs=(w@np.bincount(ind[i],weights=v,minlength=len(n)))/(w@np.bincount(ind[i],minlength=len(n)))
   deltas[m]=[v.mean(),*np.percentile(bs,[2.5,97.5])]
  tests[x+'_vs_'+y1]=dict(delta=deltas,rescued=int(((a[:,0]>0)&(b[:,0]==0)).sum()),broken=int(((a[:,0]==0)&(b[:,0]>0)).sum()))
 return dict(n=len(t),logs=len(n),pairs=int(ok.sum()),seed=42,draws=10000,arms=results,contrasts=tests)
if __name__=='__main__':
 q=compute();p=Z/'paired.json';t=p.with_suffix('.next');t.write_text(json.dumps(q,indent=2,allow_nan=False));t.replace(p)
 print({k:v['means']['score'] for k,v in q['arms'].items()})
