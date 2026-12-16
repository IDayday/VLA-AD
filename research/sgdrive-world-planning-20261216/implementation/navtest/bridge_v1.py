import score as v
from score import Path,np,read,save,now,fcntl,ProcessPoolExecutor,mp,time,os,sys
assert sys.argv[1] in ('32','33','34','36')
Z=v.ROOT.parent/('research_v'+sys.argv[1])
def block(i):
 s=slice(i,i+8);p=plans[s];dest=Z/'rows'/f'{i:05}.npz'
 if not dest.exists():
  tic=time.process_time()
  ys=[]
  for j,row in enumerate(p):
   group,rev=np.unique(row,axis=0,return_inverse=True)
   y=v.evaluate(v.data[v.tokens[i+j]],group)
   ys.append(y[rev])
  a=np.stack(ys);v.valid(a)
  with dest.with_suffix('.tmp').open('wb') as fp:np.savez(fp,tokens=v.tokens[s],poses=p,scores=a,cpu=time.process_time()-tic)
  dest.with_suffix('.tmp').replace(dest)
 with np.load(dest) as d:
  assert np.array_equal(v.tokens[s],d['tokens']) and np.array_equal(d['poses'],p)
  v.valid(d['scores']);return d['scores'],float(d['cpu'])
def main():
 global plans
 if (Z/'v1.json').exists():return
 tic=time.monotonic();assert v.initialize()==read(v.R/'identity.json')
 (Z/'rows').mkdir(exist_ok=True)
 with np.load(Z/'plans.npz') as a:
  assert np.array_equal(a['tokens'],v.tokens) and np.array_equal(a['logs'],v.logs)
  arms=a['arms'].tolist();plans=a['poses']
 assert plans.shape==(12146,len(arms),8,3) and np.isfinite(plans).all()
 rows=[];r=dict(start=now(),argv=sys.argv,pid=os.getpid(),workers=24,training=False)
 with ProcessPoolExecutor(r['workers'],mp_context=mp.get_context('fork')) as pool:
  for b in range(0,len(v.STARTS),144):
   rows.extend(pool.map(block,v.STARTS[b:b+144]))
   r.update(scenes=sum(len(x[0]) for x in rows),elapsed=time.monotonic()-tic,observed=now())
   save(Z/'v1_progress.json',r);print(r['scenes'],flush=True)
 s=np.concatenate([x[0] for x in rows]);assert s.shape==(12146,len(arms),7) and v.names[-1]=='score'
 with (Z/'v1.tmp').open('wb') as f:np.savez_compressed(f,tokens=v.tokens,logs=v.logs,metrics=v.names,arms=arms,scores=s)
 (Z/'v1.tmp').replace(Z/'v1.npz')
 r.update(cpu=sum(x[1] for x in rows),arms={k:dict(zip(v.names,m)) for k,m in zip(arms,s.mean(0)*100)})
 save(Z/'v1.json',r);print(r)
if __name__=='__main__':
 with (Z/'v1.lock').open('a') as fp:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
