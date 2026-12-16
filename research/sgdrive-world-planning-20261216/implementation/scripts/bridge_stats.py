"""Reconstruct the executed path, v1, v2 and dynamics differences on a frozen set of choices."""
from pathlib import Path
import csv,json,sys,numpy as np
D=Path(__file__).resolve().parents[1];Z=D/'research_v32';W=D/'research_v28'
sys.path.insert(0,str(Z))
from bridge import generate
def read(path):return json.loads(path.read_text())
def compute(num):
 z=D/('research_v'+str(num))
 with np.load(Z/'plans.npz') as f,np.load(D/'navtest_v2_causal/causal.npz') as c,np.load(D/'navtest_v2_learned/choices.npz') as b,np.load(W/'student.npz') as s:
  t=f['tokens'];l=f['logs'];i=f['ids'];p=f['raw'];prev=c['prev'];row=np.arange(len(t))
  for x in [c,b,s]:assert np.array_equal(t,x['tokens']) and np.array_equal(l,x['logs'])
  assert len(t)==len(set(t))==12146 and np.array_equal(b['ids'][:,-1],i)
  bank=c['plans'];assert np.array_equal(p,bank[row,i])
  ref=s['poses'][:,-1];assert np.array_equal(ref,bank[row,i+6])
  y=generate(p,f['initial']);assert np.array_equal(y[:,1:],f['poses']) and np.max(np.abs(y[:,0]-ref))<1.e-5
 with np.load(z/'plans.npz') as d:
  assert np.array_equal(t,d['tokens']) and np.array_equal(l,d['logs'])
  a=d['arms'].tolist();y=d['poses']
  assert np.isfinite(y).all() and y.shape==(len(t),3,8,3) and (y[:,:,-1]==p[:,None,-1]).all()
 if num==36:
  sys.path.insert(0,str(z))
  from interpolate import positions
  with np.load(z/'plans.npz') as inp:
   mat=inp['lengths'];assert mat.min()>=0 and np.isfinite(mat).all() and mat.shape==(len(t),3,8)
   generated=positions(p,mat)
   assert np.allclose(generated,y,rtol=0,atol=3.e-7)
 if num==34:
  sys.path.insert(0,str(z))
  from decompose import make
  with np.load(Z/'plans.npz') as f:
   assert np.array_equal(make(ref,f['poses'][:,1]),y)
 names=['learned_smooth',*a]
 with np.load(D/'navtest/compat/paired.npz') as r,np.load(z/'v1.npz') as x:
  for d in [x,r]:assert np.array_equal(t,d['tokens']) and np.array_equal(l,d['logs'])
  assert x['arms'].tolist()==a and r['arms'][-1]==names[0] and np.array_equal(x['metrics'],r['metrics'])
  v1=np.concatenate([r['scores'][:,-1:],x['scores']],1)*100
  assert x['metrics'][-1]=='score' and np.isfinite(v1).all()
  saved=read(z/'v1.json')
  for j,h in enumerate(a):assert np.isclose(saved['arms'][h]['score'],v1[:,j+1,-1].mean(),atol=1e-7,rtol=0)
 ids=np.flatnonzero(prev>=0)
 with np.load(z/'rms.npz') as b:
  assert np.array_equal(t,b['tokens']) and np.array_equal(prev,b['prev']) and b['arms'].tolist()==names
  rms=b['rms'];keys=b['keys'].tolist();thresholds=b['thresholds']
  assert len(ids)==10040 and np.isfinite(rms).all() and rms.shape==(10040,4,4)
  assert np.allclose(thresholds,[.7,.5,.1,.1]) and keys==['acceleration','jerk','yaw_rate','yaw_accel']
  fail=rms>thresholds
 g,ind,n=np.unique(l,return_inverse=True,return_counts=True);assert len(n)==136
 draws=np.random.default_rng(42).integers(len(n),size=(10000,len(n)))
 counts=np.zeros((len(draws),len(n)));np.add.at(counts,(np.arange(len(draws))[:,None],draws),1)
 def means(x):
  k=np.isfinite(x);w=np.bincount(ind[k],minlength=len(n));return np.nanmean(x),(counts@np.bincount(ind[k],weights=x[k],minlength=len(n)))/(counts@w)
 def ci(x):
  avg,bs=means(x);return [avg,*np.percentile(bs,[2.5,97.5])]
 arms={};vals={}
 for j,h in enumerate(names):
  src=z if j else W
  check=read(src/'score'/('plans_complete.json' if j else 'student_complete.json'))
  assert check['n']==len(t) and check['traffic']=='non_reactive' and check['version']=='359c7f72304bfa8273e754224a213d3751bd2340'
  with (src/'score'/f'{h}.csv').open() as f:r=list(csv.DictReader(f))
  assert np.array_equal(t,[d['token'] for d in r]) and np.array_equal(l,[d['log_name'] for d in r]) and all(d['valid']=='True' for d in r)
  def col(k):return np.array([float(v[k] or 'nan') for v in r])*100
  a1={k:col(k) for k in ['score','ego_progress','lane_keeping','drivable_area_compliance','history_comfort','no_at_fault_collisions','time_to_collision_within_bound','two_frame_extended_comfort']}
  assert abs(a1['score'].mean()-check['scores'][h])<1.e-7
  ec=a1['two_frame_extended_comfort'];assert np.array_equal(np.flatnonzero(np.isfinite(ec)),ids) and np.array_equal(ec[ids],(~fail[:,j].any(-1))*100)
  a1['v1']=v1[:,j,-1]
  for k,key in enumerate(keys):
   u=np.full(len(t),np.nan);u[ids]=fail[:,j,k]*100
   a1[key+'_failure']=u
  arms[h]=dict(means={k:np.nanmean(v) for k,v in a1.items()},failed=dict(zip(keys,fail[:,j].sum(0).tolist())),only=dict(zip(keys,(fail[:,j]&(fail[:,j].sum(1,keepdims=True)==1)).sum(0).tolist())))
  vals[h]=a1
 if num==34:
  with np.load(Z/'v1.npz') as v,np.load(Z/'rms.npz') as r:
   assert v['arms'][1]=='cubic' and r['arms'][2]=='cubic'
   with (Z/'score/cubic.csv').open() as f:rec=list(csv.DictReader(f))
   assert np.array_equal([t1['token'] for t1 in rec],t)
   vs={}
   for h in vals[names[0]]:
    if h.endswith('_failure'):
     u=keys.index(h[:-8]);vs[h]=np.full(len(t),np.nan);vs[h][ids]=(r['rms'][:,2,u]>thresholds[u])*100
    elif h=='v1':vs[h]=v['scores'][:,1,-1]*100
    else:vs[h]=np.array([float(w[h] or 'nan') for w in rec])*100
   vals['cubic']=vs
   names.append('cubic')
 contrasts={}
 pairs=[(1,0),(2,0),(3,0),(3,1),(3,2),(2,1)]
 if num==34:pairs+=[(4,1),(4,2)]
 for j,k in pairs:
  b,c=[vals[names[x]] for x in (j,k)]
  m=b['score'];v=c['score']
  contrasts[names[j]+'_vs_'+names[k]]=dict(delta={h:ci(b[h]-c[h]) for h in b},rescued=int(((m>0)&(v==0)).sum()),broken=int(((v>0)&(m==0)).sum()))
 if num==32:contrasts['interaction']=dict(delta={h:ci(sum(vals[k][h]*v for k,v in zip(names,[1,-1,-1,1]))) for h in vals[names[0]]})
 if num==34:contrasts['interaction']=dict(delta={h:ci(vals['cubic'][h]-vals['heading'][h]-vals['position'][h]+vals['learned_smooth'][h]) for h in vals[names[0]]})
 return dict(n=len(t),pairs=len(ids),logs=len(n),draws=10000,seed=42,arms=arms,contrasts=contrasts)
if __name__=='__main__':
 num=int(sys.argv[1]);q=compute(num);out=D/('research_v'+str(num))/'paired.json'
 t=out.with_suffix('.next');t.write_text(json.dumps(q,indent=2,allow_nan=False));t.replace(out)
 print({k:[v['means'][x] for x in ('score','v1','two_frame_extended_comfort')] for k,v in q['arms'].items()})
