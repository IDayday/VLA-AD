from dr_common import *
import argparse,subprocess,socket
from concurrent.futures import ThreadPoolExecutor
def worker(a):
 setup('infer/'+a.name+'/'+str(a.rank),1,True)
 import numpy as np,torch
 from dr_model import load,encoded,fresh_features
 torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(20261028);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 model,cfg,audit=load();frozen=[(p,p._version) for p in model.parameters()];cache=read(B8/'mixed17/manifests/CACHE_INDEX.json')['chunks'];cache=cache[:a.limit] if a.limit else cache;cache=cache[a.rank::a.world]
 out=ROOT/'runs'/a.name/'workers'/f'{a.rank:03d}';out.mkdir(parents=True,exist_ok=True);atomic(out/'START.json',dict(time=stamp(),rank=a.rank,world=a.world,host=socket.gethostname(),audit=audit),True);refs=[];checks=[];tic=time.monotonic();done=0
 def load_chunk(item):
  assert sha(item['array']['path'])==item['array']['sha256']
  with np.load(item['array']['path']) as z:return z['indices'].copy(),z['scene_features'].copy(),z['ego_token'].copy()
 with ThreadPoolExecutor(max_workers=1) as pool,torch.inference_mode():
  future=pool.submit(load_chunk,cache[0]) if cache else None
  for j,item in enumerate(cache):
   ids,x,e=future.result();future=pool.submit(load_chunk,cache[j+1]) if j+1<len(cache) else None;xx=torch.from_numpy(x).cuda();ee=torch.from_numpy(e).cuda();parts=[encoded(model,ee[j:j+1],xx[j:j+1]) for j in range(len(ids))];p,q,l=[torch.cat([part[k] for part in parts],0) for k in range(3)]
   if a.smoke:
    p1,q1,_=encoded(model,ee[:1],xx[:1]);err=float((p1-p[:1]).abs().max());qe=float((q1-q[:1]).abs().max());assert max(err,qe)<1e-4;assert int(q1.argmax(-1))==int(q[:1].argmax(-1));checks.append(dict(index=int(ids[0]),serial_plans_error=err,serial_proxy_error=qe))
    if a.rank==0 and j==0:
     features={k:v[None].cuda() for k,v in fresh_features(int(ids[0]),cfg).items()};native=model(features);ne=float((native['proposals']-p[:1]).abs().max());nq=float((native['pdm_score']-q[:1]).abs().max());assert max(ne,nq)<1e-4 and int(native['pdm_score'].argmax(-1))==int(q[:1].argmax(-1));checks.append(dict(fresh_full_forward_plans_error=ne,fresh_full_forward_proxy_error=nq))
   p,q,l=[t.cpu().numpy() for t in [p,q,l]];assert np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(l).all()
   refs.append(save_npz(out/'chunks'/f'{j:05d}.npz',indices=ids,plans=p,proxy=q,logits=l,selected=q.argmax(-1)));done+=len(ids);atomic(out/'LIVE.json',dict(status='GENERATING_OFFICIAL64',time=stamp(),scenes=done,total=sum(len(c['indices']) for c in cache),seconds=time.monotonic()-tic))
 assert all(p._version==v and p.grad is None for p,v in frozen)
 atomic(out/'COMPLETE.json',dict(status='PASS_DR1_INFER_WORKER',time=stamp(),rank=a.rank,world=a.world,scenes=done,chunks=refs,checks=checks,seconds=time.monotonic()-tic,source=ref(__file__),load_audit=audit,weights_unchanged=True),True)
 print('INFER_PASS',a.rank,done,flush=True)
def bundle(a):
 setup('bundle/'+a.name+'/'+str(a.shard));devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');n=len(devices);world=n*a.shards;out=ROOT/'resources/bundles'/a.name/f'{a.shard:02d}';out.mkdir(parents=True,exist_ok=True);children=[];tic=time.monotonic()
 for local,device in enumerate(devices):
  rank=a.shard*n+local;f=(out/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'worker','--name',a.name,'--rank',str(rank),'--world',str(world),'--limit',str(a.limit)]
  if a.smoke:cmd+=['--smoke']
  c=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=f,stderr=subprocess.STDOUT,start_new_session=True);f.close();children.append((rank,c))
 while any(c.poll() is None for _,c in children):
  if any(c.poll() not in [None,0] for _,c in children):
   for _,c in children:
    if c.poll() is None:c.terminate()
   for _,c in children:c.wait(timeout=60)
   raise RuntimeError('Official64 worker failed; rank logs retained')
  time.sleep(5)
 assert all(c.returncode==0 for _,c in children);rs=[read(ROOT/'runs'/a.name/'workers'/f'{rank:03d}/COMPLETE.json') for rank,_ in children];assert all(r['status']=='PASS_DR1_INFER_WORKER' for r in rs)
 atomic(out/'COMPLETE.json',dict(status='PASS_DR1_INFER_BUNDLE',time=stamp(),world=world,scenes=sum(r['scenes'] for r in rs),seconds=time.monotonic()-tic,ranks=[r for r,_ in children]),True);print('BUNDLE_PASS',a.shard,flush=True)
def collect(a):
 setup('collect/'+a.name);import numpy as np
 cache=read(B8/'mixed17/manifests/CACHE_INDEX.json')['chunks'];cache=cache[:a.limit] if a.limit else cache;wanted=sorted(i for r in cache for i in r['indices']);loc={i:j for j,i in enumerate(wanted)};p=np.full((len(wanted),64,8,3),np.nan,np.float32);q=np.full((len(wanted),64),np.nan,np.float32);l=np.full((len(wanted),64,6),np.nan,np.float32);seen=[];sources=[];checks=[]
 for rank in range(a.world):
  r=read(ROOT/'runs'/a.name/'workers'/f'{rank:03d}/COMPLETE.json');assert r['world']==a.world and r['weights_unchanged'];checks+=r['checks']
  for f in r['chunks']:
   assert sha(f['path'])==f['sha256'];sources.append(f)
   with np.load(f['path']) as z:
    ids=z['indices'].tolist();seen+=ids;ix=[loc[i] for i in ids];p[ix]=z['plans'];q[ix]=z['proxy'];l[ix]=z['logits'];assert np.array_equal(z['selected'],z['proxy'].argmax(-1))
 assert sorted(seen)==wanted and len(seen)==len(set(seen)) and np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(l).all()
 out=ROOT/'runs'/a.name;out.mkdir(parents=True,exist_ok=True);npys={k:npy(out/(k+'.npy'),v) for k,v in dict(INDICES=np.array(wanted,np.int64),PLANS=p,PROXY=q,LOGITS=l,SELECTED=q.argmax(-1)).items()}
 atomic(out/'COMPLETE.json',dict(status='PASS_DR1_COMPLETE_INFERENCE',time=stamp(),scenes=len(wanted),world=a.world,arrays=npys,chunks=sources,checks=checks,true_scores_not_read=True,source=ref(__file__)),True);print('COLLECT_PASS',len(wanted),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','bundle','collect']);p.add_argument('--name',required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--limit',type=int,default=0);p.add_argument('--smoke',action='store_true');a=p.parse_args();globals()[a.action](a)
