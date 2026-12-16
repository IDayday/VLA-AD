"""V2.2 fixed traffic. Share a raw result only for exact poses in the same frame and devkit. Recompute EC by policy."""
from common import *
import common as mod
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
import pickle
W=Z
Z=D/'research_v30';Q=Z/'score'
sys.path.insert(0,str(Z))
from choice import replay,arms

def score(k,m,p):
 tr=Trajectory(p,sampling)
 r,b=api.pdm_score(metric_cache=m,model_trajectory=tr,future_sampling=fut,simulator=mod.sim,scorer=mod.scorer,traffic_agents_policy=mod.traffic)
 r['valid']=True;r['token']=k;r['log_name']=m.log_name;r['frame_type']=m.scene_type;r['start_time']=m.timepoint.time_s
 end=relative_to_absolute_poses(m.ego_state.rear_axle,[StateSE2(*p[-1])])[0]
 r['endpoint_x']=end.x;r['endpoint_y']=end.y;r['start_point_x']=m.ego_state.rear_axle.x;r['start_point_y']=m.ego_state.rear_axle.y
 r['ego_simulated_states']=[b]
 return r
def batch(i):
 seq=[]
 a=i//8*8
 for start in range(a,min(i+12,N),8):
  f=Z/'pred'/f'{start:05}.npz'
  while not f.exists():
   rec=list((D/'records').glob('world_six_*/lease.json'))
   assert len(rec)==1 and read(rec[0])['state']=='running'
   time.sleep(3)
  with np.load(f) as b:
   assert np.array_equal(tokens[start:start+8],b['tokens']) and np.array_equal(logs[start:start+8],b['logs'])
   seq.append((b['ix'],b['sub']))
 ix,u=map(np.concatenate,zip(*seq))
 poses[i:i+12]=replay(plans[a:a+len(u)],full[a:a+len(u)],ix,u)[0][i-a:i-a+12]

 sl=slice(i,i+12);f=dest/f'{i:05}.pkl'
 tic=time.process_time()
 if not f.exists():
  out=[];extra=0
  with (W/'score/reference'/f.name).open('rb') as old:
   prev,data,_,_,version=pickle.load(old)
   assert rev==version and np.array_equal(data.token,np.repeat(tokens[sl],5)) and np.array_equal(data.log_name,np.repeat(logs[sl],5))

  for j,k in enumerate(tokens[sl],i):
   group={v.tobytes():data.iloc[[5*(j-i)+c]] for c,v in enumerate(prev[j-i])}
   m=None
   for p in poses[j]:
    key=p.tobytes()
    if key not in group:
     if m is None:m=loader.get_from_token(k);assert m.log_name==logs[j]
     group[key]=score(k,m,p);extra+=1
    out.append(group[key])
  df=pd.concat(out,ignore_index=True)
  assert df.valid.all() and len(df)==len(tokens[sl])*len(arms)
  with f.with_suffix('.tmp').open('wb') as fp:pickle.dump((poses[sl],df,extra,time.process_time()-tic,rev),fp,protocol=4)
  f.with_suffix('.tmp').replace(f)
 with f.open('rb') as fp:old,df,extra,cpu,version=pickle.load(fp)
 assert np.array_equal(old,poses[sl]) and rev==version and np.array_equal(df.token,np.repeat(tokens[sl],len(arms))) and np.array_equal(df.log_name,np.repeat(logs[sl],len(arms)))
 return len(tokens[sl]),extra,cpu
def aggregate(col):
 seq=[]
 for i in range(0,N,12):
  with (dest/f'{i:05}.pkl').open('rb') as fp:
   p,d,_,_,v=pickle.load(fp);assert v==rev and np.array_equal(p,poses[i:i+12])
   seq.append(d.iloc[col::len(arms)].copy())
 d=pd.concat(seq,ignore_index=True);assert d.valid.all() and np.array_equal(d.token,tokens)
 mapping=api.infer_start_adjacent_mapping(d);assert len(mapping)==10040
 d=api.compute_final_scores(api.create_scene_aggregators(mapping,d,fut))
 assert d.score.between(0,1).all() and d.two_frame_extended_comfort.notna().sum()==10040 and np.array_equal(d.token,tokens)
 arm=arms[col]
 f=Q/(arm+'.csv');d.to_csv(f.with_suffix('.next'),index=False);f.with_suffix('.next').replace(f)
 return arm,d.score.mean()*100
def source():
 with np.load(W/'reference.npz') as d:
  assert np.array_equal(tokens,d['tokens']) and np.array_equal(logs,d['logs'])
  plans=d['world_poses'];full=d['world_score']
 while not (Z/'predicted.json').exists():
  rec=list((D/'records').glob('world_six_*/lease.json'))
  assert len(rec)==1 and read(rec[0])['state']=='running'
  time.sleep(8)
 assert read(Z/'predicted.json')['scenes']==N
 seq=[]
 for i in range(0,N,8):
  with np.load(Z/'pred'/f'{i:05}.npz') as b:
   assert np.array_equal(tokens[i:i+8],b['tokens']) and np.array_equal(logs[i:i+8],b['logs'])
   seq.append((b['ix'],b['sub']))
 ix,u=map(np.concatenate,zip(*seq))
 y,ids=replay(plans,full,ix,u)
 path=Z/'six.npz'
 with path.with_suffix('.tmp').open('wb') as fp:np.savez_compressed(fp,tokens=tokens,logs=logs,ix=ix,utility=u,poses=y,ids=ids,arms=arms)
 path.with_suffix('.tmp').replace(path)
 return arms,y
if __name__=='__main__':
 key=sys.argv[1];assert key=='six'
 guard=lock('v30six');dest=Q/key;dest.mkdir(parents=True,exist_ok=True)
 final=Q/(key+'_complete.json')
 if final.exists():sys.exit()
 with np.load(W/'reference.npz') as d:
  assert np.array_equal(tokens,d['tokens']) and np.array_equal(logs,d['logs'])
  plans=d['world_poses'];full=d['world_score']
 poses=np.empty((N,3,8,3),np.float32)
 (Z/(key+'_official.yaml')).write_text(OmegaConf.to_yaml(cfg,resolve=False))

 start=time.monotonic();workers=int(sys.argv[2]);n=total=0;cost=0.
 with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork'),initializer=init) as pool:
  for m,a,b in batches(pool,batch,range(0,N,12)):
   n+=m;total+=a;cost+=b
   if n%600==0 or n==N:
    q=dict(n=n,arms=arms,unique=total,workers=workers,cpu=cost,utc=time.time(),seconds=time.monotonic()-start,version=rev,traffic=cfg.traffic_agents,pid=os.getpid(),cmd=sys.argv)
    print(q,flush=True);save(Q/(key+'_progress.json'),q)
 assert n==N
 arms,poses=source()
 assert poses.shape==(N,len(arms),8,3) and poses.dtype==np.float32 and np.isfinite(poses).all()
 with ProcessPoolExecutor(len(arms),mp_context=mp.get_context('fork')) as pool:results=dict(pool.map(aggregate,range(len(arms))))
 q.update(scores=results,elapsed_including_ec=time.monotonic()-start)
 save(final,q);print(q)
