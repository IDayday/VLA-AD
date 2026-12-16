from common import *
from concurrent.futures import ThreadPoolExecutor
def load(i):
 f=f'{i:05}.npz';sl=slice(i,i+8)
 with np.load(Z/'roll'/f) as a,np.load(Z/'pred'/f) as b:
  assert np.array_equal(a['tokens'],tokens[sl]) and np.array_equal(b['tokens'],tokens[sl]) and np.array_equal(b['logs'],logs[sl])
  return [a[k] for k in ['poses','sim','times','orig']]+[b[k] for k in ['official','reverse','components']]
def select(log):
 ix=np.where(logs==log)[0];ix=ix[np.argsort(times[ix],kind='stable')]
 ids={};out=[]
 for i in ix:
  j=prev[i];first=int(official[i].argmax());e=np.zeros(64,bool)
  if j<0:pick=first
  else:
   k=round((times[i]-times[j])/.1);assert 1<=k<=6 and j in ids
   x=sim[i,:,:-k];p=sim[j,ids[j],k:]
   e=ec(x,np.tile(p[None],(64,1,1)),np.arange(x.shape[1])*.1)
   pick=int((official[i].astype(float)+np.log(.99*e+.01)).argmax())
  ids[i]=pick;out.append((i,pick,e))
 return out
if __name__=='__main__':
 guard=lock('choose')
 if (Z/'selected.json').exists():sys.exit()
 assert read(Z/'predicted.json')['scenes']==read(Z/'rolled.json')['scenes']==N
 start=time.monotonic()
 with ThreadPoolExecutor(10) as pool:
  plans,sim,times,orig,official,reverse,z=[np.concatenate(a) for a in zip(*pool.map(load,range(0,N,8)))]
 assert plans.shape==(N,64,8,3) and sim.shape==(N,64,41,11)
 assert all(np.isfinite(y).all() for y in (plans,sim,times,official,reverse,z))
 df=pd.DataFrame(dict(token=tokens,log_name=logs,start_time=times,frame_type=[api.SceneFrameType.ORIGINAL if k else api.SceneFrameType.SYNTHETIC for k in orig]))
 mapping=api.infer_start_adjacent_mapping(df)
 ind={t:i for i,t in enumerate(tokens)}
 prev=np.array([ind[mapping[t]] if t in mapping else -1 for t in tokens])
 assert (prev>=0).sum()==10040
 with np.load(D/'navtest_v2_causal/causal.npz') as q:
  assert np.array_equal(q['prev'],prev) and np.array_equal(q['tokens'],tokens)
  six=q['plans'][:,:6]
 ids=np.full(N,-1);passed=np.zeros((N,64),bool)
 with ProcessPoolExecutor(22,mp_context=mp.get_context('fork')) as pool:
  for rows in pool.map(select,np.unique(logs)):
   for i,j,b in rows:assert ids[i]==-1;ids[i]=j;passed[i]=b
 assert ids.min()>=0
 # Components NC, DAC, DDC, TTC, progress, comfort. Use stable log-sigmoid for the transferred rule.
 s=-np.logaddexp(0.,-z.astype(float))
 late=s[:,:,:3]@np.array([10.,13.,6.])+np.log(np.exp(s[:,:,3:])@np.array([14.,15.,2.1]))
 mix=.5*(late+reverse)
 ix=np.column_stack([official.argmax(1),ids,reverse.argmax(1),late.argmax(1),mix.argmax(1)])
 arm=['world','world_inertia','world_on_six','components','mix']
 poses=np.stack([bank[np.arange(N),ix[:,j]] for j,bank in enumerate([plans,plans,six,six,six])],1)
 tmp=Z/'reference.tmp.npz'
 np.savez_compressed(tmp,tokens=tokens,logs=logs,arms=arm,ids=ix,poses=poses,world_poses=plans,world_score=official,world_on_six=reverse,components=z,prev=prev,passed=passed)
 tmp.replace(Z/'reference.npz')
 record=dict(scenes=N,groups=len(set(logs)),n_changed=int((ids!=ix[:,0]).sum()),passes=int(passed[np.arange(N),ids].sum()),arms=arm,pairs=len(mapping),utc=time.time(),version=rev,seconds=time.monotonic()-start)
 print(record);save(Z/'selected.json',record)
