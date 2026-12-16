"""Descriptive slices of an already scored policy pair, no new fitting or selection."""
from pathlib import Path
import numpy as np,csv,json
Z=Path(__file__).resolve().parent;W=Z.parent/'research_v28'
def compute(save=False):
 a=np.load(W/'reference.npz');b=np.load(Z/'plans.npz');t=a['tokens'];l=a['logs']
 q=np.load(W/'student.npz');assert all(np.array_equal(t,u['tokens']) and np.array_equal(l,u['logs']) for u in [b,q])
 assert q['arms'][0]=='rl' and b['arms'][2]=='sg_intent' and a['arms'][1]=='world_inertia'
 x=q['poses'][:,0].astype(float);p=a['world_poses'];s=a['world_score'].astype(float);i=a['ids'][:,1];j=b['ids'][:,2]
 lat=(p[...,1]-x[:,None,:,1])*np.cos(x[:,None,:,2])-(p[...,0]-x[:,None,:,0])*np.sin(x[:,None,:,2])
 d=np.sqrt(np.mean(lat**2,-1));w=json.loads((Z/'sealed.json').read_text())['width']
 bias=np.log(.01+.99*a['passed']);assert np.array_equal(i,(s+bias).argmax(1))
 same=(s-np.log1p((d/w)**2)+bias).argmax(1)
 assert np.array_equal(j,(s-np.log1p((d/w)**2)+np.log(.01+.99*b['passed'][:,2])).argmax(1))
 changed=i!=j;direct=i!=same;prop=same!=j
 heading=np.abs(np.rad2deg(x[:,-1,2]));rms=d[np.arange(len(i)),i]
 cols=['score','no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','two_frame_extended_comfort']
 def read(f):
  with f.open() as fp:rows=list(csv.DictReader(fp))
  assert all(r['valid']=='True' for r in rows) and np.array_equal(t,[r['token'] for r in rows]) and np.array_equal(l,[r['log_name'] for r in rows])
  return np.array([[float(r[k] or 'nan') for k in cols] for r in rows])
 u=read(W/'score/world_inertia.csv');v=read(Z/'score/sg_intent.csv')
 assert np.array_equal(np.isfinite(u[:,-1]),np.isfinite(v[:,-1])) and np.isfinite(u[:,-1]).sum()==10040
 _,idx=np.unique(l,return_inverse=True)
 draws=np.random.default_rng(42).integers(136,size=(10000,136))
 def stats(m):
  a=u[m];b=v[m];z=(b-a)*100
  n=np.bincount(idx[m],minlength=136)[draws].sum(1)
  y=np.bincount(idx[m],weights=z[:,0],minlength=136)[draws].sum(1)
  assert n.min()>0
  ans=dict(n=int(m.sum()),changed=int(changed[m].sum()),direct=int(direct[m].sum()),history_changes=int(prop[m].sum()),ec_n=int(np.isfinite(a[:,-1]).sum()),delta=[z[:,0].mean(),*np.percentile(y/n,[2.5,97.5])],progress=z[:,4].mean(),ec=np.nanmean(z[:,-1]))
  for k,h in enumerate(['zero','nc','dac','ttc']):
   old=a[:,k]==0 if k==0 else a[:,k]<1
   new=b[:,k]==0 if k==0 else b[:,k]<1
   ans[h]=[int((old&~new).sum()),int((~old&new).sum())]
  return ans
 if save:
  with (Z/'scene_effect.csv').open('w') as f:
   writer=csv.writer(f);writer.writerow(['token','log','heading_deg','lat_rms','world_idx','same_history_idx','sg_idx']+['world_'+k for k in cols]+['sg_'+k for k in cols])
   writer.writerows(zip(t,l,heading,rms,i,same,j,*u.T,*v.T))
 return {k:stats(m) for k,m in dict(all=np.ones(len(t),bool),straight=heading<15,curve=(heading>=15)&(heading<45),turn=heading>=45,near=rms<w,far=rms>=w,changed=changed,propagated_only=prop&~direct).items()}
if __name__=='__main__':
 r=compute(True);(Z/'diagnosis.json').write_text(json.dumps(r,indent=2,allow_nan=False))
 for k,v in r.items():print(k,v['n'],v['changed'],v['direct'],v['history_changes'],np.round(v['delta'],3),v['zero'],v['nc'],v['dac'],v['ttc'],round(v['progress'],3),round(v['ec'],3))
