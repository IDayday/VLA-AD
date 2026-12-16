"""Post hoc cuts of fixed endpoint interventions. No deployment inputs from this analysis."""
from pathlib import Path
import csv,json,numpy as np,sys
D=Path(__file__).resolve().parents[1]
def offset(p,z):
 # Closest point on the original plan in XY. Positive to its left.
 x=np.concatenate([np.zeros((len(p),1,2)),p[:,:,:2]],1)
 vec=np.diff(x,axis=1);d=z[:,0:7,None,:2]-x[:,None,:-1]
 n=np.square(vec).sum(-1)[:,None,:]
 t=((vec[:,None]*d).sum(-1)/np.maximum(n,1e-10)).clip(0,1)
 r=d-vec[:,None]*t[...,None];ds=np.linalg.norm(r,axis=-1)
 u=(vec[:,None,:,0]*r[...,1]-vec[:,None,:,1]*r[...,0])/np.sqrt(np.maximum(n,1e-10))
 return np.take_along_axis(u,ds.argmin(2)[...,None],axis=2).squeeze(2)
def compute(num):
 Z=D/('research_v'+str(num));W=D/'research_v28'
 with np.load(W/'student.npz') as a,np.load(Z/'plans.npz') as b:
  ref=a['poses'][:,-1];tokens=a['tokens'];logs=a['logs'];names=b['arms'].tolist();pred=b['poses']
  assert np.array_equal(tokens,b['tokens']) and np.array_equal(logs,b['logs']) and np.array_equal(pred[:,0,-1],ref[:,-1])
 def cols(key):
  source=W if key=='learned_smooth' else Z
  with (source/'score'/f'{key}.csv').open() as f:r=list(csv.DictReader(f))
  assert np.array_equal([d['token'] for d in r],tokens)
  return np.array([[float(v[k]) for k in ['score','drivable_area_compliance','lane_keeping','no_at_fault_collisions','ego_progress']] for v in r])
 base=cols('learned_smooth');q={}
 yaw=ref[:,-1,2];deg=np.abs(np.degrees(yaw))
 bins=dict(all=np.ones(len(tokens),bool),straight=deg<15,moderate=(deg>=15)&(deg<45),large=deg>=45)
 for j,k in enumerate(names):
  v=cols(k);result={}
  side=offset(ref,pred[:,j])
  signed=side*np.sign(yaw)[:,None]
  deviation=np.abs(side).max(-1)
  inside=signed.mean(1)>0
  bad=(base[:,1]==1)&(v[:,1]<1);good=(v[:,1]==1)&(base[:,1]<1)
  for label,m in bins.items():
   b=m&bad;metrics=(v[m]-base[m]).mean(0)*100
   d=dict(scenes=int(m.sum()),logs=len(set(logs[m])),score=metrics[0],dac=metrics[1],lane=metrics[2],nc=metrics[3],progress=metrics[4],broken=int(b.sum()),rescued=int((m&good).sum()),new_contact=int((m&(v[:,3]<1)&(base[:,3]==1)).sum()),median_abs_lateral=float(np.median(deviation[m])),p90_abs_lateral=float(np.percentile(deviation[m],90)))
   if b.any():d.update(broken_median_abs_lateral=float(np.median(deviation[b])),broken_mean_inside=int((b&inside).sum()),broken_mean_outside=int((b&(signed.mean(1)<0)).sum()))
   result[label]=d
  q[k]=result
 return q
if __name__=='__main__':
 n=int(sys.argv[1]);z=compute(n);p=D/('research_v'+str(n))/'geometry.json';t=p.with_suffix('.next')
 t.write_text(json.dumps(z,indent=2,allow_nan=False));t.replace(p)
