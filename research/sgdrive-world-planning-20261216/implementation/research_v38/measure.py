"""Reconstruct selected indices before opening metric CSVs. Paired full-set log bootstrap."""
from pathlib import Path
import numpy as np,json,sys,csv
Z=Path(__file__).resolve().parent;D=Z.parent;W=D/'research_v28'
sys.path.insert(0,str(D/'research_v35'))
from fusion import prior
arms=['sg_frame','world_last','sg_last']
def read(p):return json.loads(p.read_text())
def compute():
 with np.load(W/'reference.npz') as a,np.load(W/'student.npz') as b,np.load(D/'research_v35/plans.npz') as c,np.load(Z/'plans.npz') as d:
  t,l=a['tokens'],a['logs'];prev=a['prev'];ok=prev>=0
  assert len(t)==len(set(t))==12146 and ok.sum()==10040
  for f in (b,c,d):assert np.array_equal(f['tokens'],t) and np.array_equal(f['logs'],l)
  y=a['world_poses'];assert d['arms'].tolist()==arms
  world=a['world_score'].astype(float)
  sg=world+prior(y,b['poses'][:,0],read(Z/'sealed.json')['width'])
  s=np.stack([sg,world,sg],axis=1)
  passes=d['passed'];assert not passes[~ok].any()
  ids=(s+np.log(.01+.99*passes)).argmax(2)
  assert np.array_equal(ids,d['ids']) and np.array_equal(d['poses'],y[np.arange(len(t))[:,None],ids])
  actual=np.take_along_axis(passes,ids[...,None],axis=-1).squeeze(2)
  base=a['ids'][:,1]
  assert not passes[:,0].any() and np.array_equal(ids[:,0],sg.argmax(1))
  bank=dict(world=a['ids'][:,0],world_inertia=base,sg_intent=c['ids'][:,2],**dict(zip(arms,ids.T)))
  for x in ['world','sg_frame']:
   k,h=('world_last','world_inertia') if x=='world' else ('sg_last','sg_intent')
   assert np.array_equal(bank[x][~ok],bank[k][~ok]) and np.array_equal(bank[x][~ok],bank[h][~ok])
   m=ok&(bank[h][prev]==bank[x][prev])
   assert np.array_equal(bank[k][m],bank[h][m])
 _,ind,n=np.unique(l,return_inverse=True,return_counts=True);assert len(n)==136
 draws=np.random.default_rng(42).integers(len(n),size=(10000,len(n)))
 w=np.zeros((len(draws),len(n)));np.add.at(w,(np.arange(len(draws))[:,None],draws),1)
 metrics=['score','no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound','lane_keeping','history_comfort','two_frame_extended_comfort']
 data={};results={};tests={}
 for j,k in enumerate(['world_inertia',*arms,'sg_intent','world']):
  root=D/'research_v35' if j==4 else Z if j in (1,2,3) else W
  complete=read(root/'score'/('plans_complete.json' if root!=W else 'reference_complete.json'))
  assert complete['n']==12146 and complete['traffic']=='non_reactive' and complete['version']=='359c7f72304bfa8273e754224a213d3751bd2340'
  with (root/'score'/f'{k}.csv').open() as f:rows=list(csv.DictReader(f))
  assert np.array_equal(t,[r['token'] for r in rows]) and np.array_equal(l,[r['log_name'] for r in rows]) and all(r['valid']=='True' for r in rows)
  vals=np.array([[float(r[h] or 'nan') for h in metrics] for r in rows])*100
  assert np.isfinite(vals[:,:-1]).all() and np.array_equal(np.isfinite(vals[:,-1]),ok)
  if j==0:assert vals[ok,-1].min()>=0
  assert abs(vals[:,0].mean()-complete['scores'][k])<1.e-7
  data[k]=vals
  results[k]=dict(means=dict(zip(metrics,np.nanmean(vals,axis=0))),changed=int((bank[k]!=base).sum()))
 data['interaction']=data['sg_intent']-data['world_inertia']
 data['frame_gap']=data['sg_frame']-data['world']
 for x,y1 in [('sg_frame','world'),('sg_last','world_last'),('sg_intent','world_inertia'),('world_last','world'),('world_inertia','world_last'),('sg_last','sg_frame'),('sg_intent','sg_last'),('interaction','frame_gap')]:
  a,b=data[x],data[y1];z=a-b;deltas={}
  for j,m in enumerate(metrics):
   i=np.isfinite(z[:,j]);v=z[i,j]
   bs=(w@np.bincount(ind[i],weights=v,minlength=len(n)))/(w@np.bincount(ind[i],minlength=len(n)))
   deltas[m]=[v.mean(),*np.percentile(bs,[2.5,97.5])]
  if x=='interaction':
   tests['interaction']=dict(delta=deltas)
   continue
  tests[x+'_vs_'+y1]=dict(delta=deltas,changed=int((bank[x]!=bank[y1]).sum()),rescued=int(((a[:,0]>0)&(b[:,0]==0)).sum()),broken=int(((a[:,0]==0)&(b[:,0]>0)).sum()))
 return dict(n=len(t),logs=len(n),pairs=int(ok.sum()),seed=42,draws=10000,arms=results,contrasts=tests)
if __name__=='__main__':
 q=compute();p=Z/'paired.json';t=p.with_suffix('.next');t.write_text(json.dumps(q,indent=2,allow_nan=False));t.replace(p)
 print({k:v['means']['score'] for k,v in q['arms'].items()})
