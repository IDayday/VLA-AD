"""True v1 evaluation of a continued-RL Base; no old experts, proxy plans or synthetic score reuse."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,collections
BASE=ROOT/'stage5_synthetic_rl'
def evaluation(a):return BASE/f'evaluation/segment{a.segment:02d}' if a.branch=='formal' else BASE/f'evaluation/{a.branch}/segment{a.segment:02d}'
def publication(a):
 environment('syn_base_publication');check_code();import torch
 source=BASE/f'runs/{a.branch}/segment{a.segment:02d}/COMPLETE.json';done=read(source);assert not done['engineering_only'];saved=torch.load(done['weights']['path'],map_location='cpu',weights_only=False);old=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json');native=torch.load(old['weights']['path'],map_location='cpu',weights_only=False)['state']
 assert set(saved['head'])==set(native)
 for k in native:
  if k.startswith(('feature_encoder.','eta.','ddim_','ddpm_')):assert torch.equal(native[k],saved['head'][k]),k
 target=BASE/f'published/{a.branch}_segment{a.segment:02d}.ckpt';target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();tmp=target.with_suffix('.tmp');torch.save(dict(state_dict={'agent.action_head.'+k:v for k,v in saved['head'].items()},epoch=0,global_step=done['completed_updates'],b13_parent=old['source_checkpoint'],b13_original_actor=done['weights'],b13_new_base=True),tmp);os.link(tmp,target);tmp.unlink()
 cfg=read(B1/'configs/repair_final_baseline.json');cfg.update(checkpoint=str(target),checkpoint_sha256=sha(target));path=evaluation(a)/'MODEL.json';atomic(path,dict(status='PUBLISHED_B13_SYN_CONTINUED_BASE',time=stamp(),config=cfg,source=ref(source),actor=done['weights'],checkpoint=ref(target),completed_updates=done['completed_updates'],VLM_and_interface_frozen=True,no_trajectory_score_claim_yet=True),True);print('B13_SYN_BASE_PUBLISHED',a.segment,done['completed_updates'],flush=True)
def prepare_dev():
 check_code();import numpy as np
 meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');groups=collections.defaultdict(list)
 for i in meta['indices']['TUNE']:groups[meta['sessions'][i]].append(i)
 keys=sorted(groups);size=np.array([len(groups[k]) for k in keys]);quota=size*4096/size.sum();counts=np.floor(quota).astype(int)
 for j in np.argsort(-(quota-counts))[:4096-counts.sum()]:counts[j]+=1
 rng=np.random.default_rng(20261113);ids=sorted(i for k,n in zip(keys,counts) for i in rng.choice(groups[k],int(n),replace=False).tolist());assert len(ids)==4096
 atomic(BASE/'resources/REAL_DEV4096.json',dict(status='FROZEN_B13_REAL_NATURAL_DEV4096',time=stamp(),indices=ids,source_population='TUNE',sampling='proportional session quotas, no outcome selection',sessions=len(keys),not_full_TUNE=True),True)
class Inputs:
 def __init__(self):
  import numpy as np
  proof=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');self.mapping=np.load(proof['mapping'],mmap_mode='r');self.paths=proof['shards'];self.opened=collections.OrderedDict()
 def one(self,i):
  import numpy as np,torch
  shard,offset=self.mapping[i];shard=int(shard)
  if shard not in self.opened:
   p=Path(self.paths[shard]);self.opened[shard]={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ['z','aux']}
   if len(self.opened)>24:self.opened.popitem(last=False)
  return {k:torch.tensor(np.array(v[offset]),device='cuda')[None] for k,v in self.opened[shard].items()}
def score_init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('syn_base_eval_score/'+str(os.getpid()))
def worker(a):
 environment(f'syn_base_eval/S{a.segment}/{a.population}/{a.rank}');check_code();import torch,numpy as np
 from b10_driver_teacher import load_head,sample_chain
 from b13_strength_collect import score,FIELDS
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');manifest=read(evaluation(a)/'MODEL.json');head=load_head().requires_grad_(False);saved=torch.load(manifest['actor']['path'],map_location='cuda',weights_only=False);head.load_state_dict(saved['head']);head.eval();inputs=Inputs();ordinary=read(W/'1028-drivor_trajectory_selection_batch8/manifests/ORDINARY.json')['rows'];ids=read(BASE/'resources/REAL_DEV4096.json')['indices'] if a.population=='DEV4096' else meta['indices'][a.population];ids=ids[:32] if a.scope=='smoke' else ids;ids=ids[a.rank::a.world];root=evaluation(a)/a.scope/a.population;begin=time.monotonic();count=0
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(i,plans,future):
   result=future.result(timeout=1800);components=np.array([[r['score'][k] for k in FIELDS] for r in result]);folder=root/f'cases/{i:06d}';artifact=npz(folder/'OUTPUTS.npz',trajectories=plans,components=components);atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_TRUE_CASE',time=stamp(),index=i,token=meta['tokens'][i],arrays=artifact,model=manifest['actor'],noises=list(range(5))),True)
  for i in ids:
   if (root/f'cases/{i:06d}/COMPLETE.json').exists():count+=1;continue
   e=inputs.one(i);row=dict(ordinary[i]);metric=row['metric_cache'];legacy='/mnt/sjc_workspace/ReCogDrive/'
   if metric.startswith(legacy):metric=str(W/metric[len(legacy):])
   with torch.no_grad():plans=np.stack([sample_chain(head,e['z'],e['aux'],row['token'],noise=n)[1].cpu().numpy() for n in range(5)])
   job=dict(token=row['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=manifest['config']['scoring'],records=[dict(arm='continued_Base',seed_index=n,trajectory=plans[n].tolist()) for n in range(5)]);pending.append(writer.submit(commit,i,plans,scoring.submit(score,job)))
   if len(pending)>=2:pending.pop(0).result()
   count+=1
   if count%10==0:atomic(root/f'rank{a.rank:03d}_LIVE.json',dict(time=stamp(),done=count,total=len(ids),seconds=time.monotonic()-begin))
  for future in pending:future.result()
 atomic(root/f'rank{a.rank:03d}_COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_EVAL_RANK',time=stamp(),scenes=len(ids),rank=a.rank,world=a.world,actual_new_original_G=True),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=evaluation(a)/a.scope/a.population/'launcher';out.mkdir(parents=True,exist_ok=True);children=[];begin=time.monotonic()
 for j in range(64):
  log=(out/f'rank{j:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--segment',str(a.segment),'--branch',a.branch,'--population',a.population,'--scope',a.scope,'--rank',str(j),'--world','64'];children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT),log,j))
 failures=[]
 for child,log,j in children:
  rc=child.wait();log.close()
  if rc:failures.append(dict(rank=j,returncode=rc))
 assert not failures,failures
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_EVAL_POOL',time=stamp(),seconds=time.monotonic()-begin,population=a.population),True)
def merge(a):
 check_code();import numpy as np
 meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');ids=np.array(read(BASE/'resources/REAL_DEV4096.json')['indices'] if a.population=='DEV4096' else meta['indices'][a.population]);ids=ids[:32] if a.scope=='smoke' else ids;root=evaluation(a)/a.scope/a.population;records=[read(root/f'cases/{i:06d}/COMPLETE.json') for i in ids];assert [d['index'] for d in records]==ids.tolist();values=np.stack([np.load(d['arrays']['path'])['components'] for d in records]);reference=np.load(W/'1028-drivor_trajectory_selection_batch8/analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');baseline=np.array(reference[ids,0,:,0])*100;current=values[...,0]*100;delta=current.mean(1)-baseline.mean(1);bands=[]
 for label,mask in [('failure',baseline.mean(1)<70),('middle',(baseline.mean(1)>=70)&(baseline.mean(1)<=90)),('high',baseline.mean(1)>90)]:
  bands.append(dict(group=label,scenes=int(mask.sum()),delta=float(delta[mask].mean()) if mask.any() else 0.,contribution=float(delta[mask].sum()/len(ids))))
 result=npz(root/'RESULTS.npz',indices=ids,components=values,selected_PDMS=current,Base_PDMS=baseline);atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_TRUE_FULL_EVALUATION',time=stamp(),population=a.population,scenes=len(ids),PDMS=float(current.mean()),Base_PDMS=float(baseline.mean()),delta=float(delta.mean()),bands=bands,per_noise_PDMS=current.mean(0).tolist(),result=result,engineering_only=a.scope=='smoke',standard_real_NAVSIM=True),True);print('B13_NEW_BASE_EVAL_COMPLETE',a.segment,a.population,float(current.mean()),float(delta.mean()),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['publication','prepare_dev','worker','pool','merge']);p.add_argument('--segment',type=int,default=0);p.add_argument('--branch',default='formal');p.add_argument('--population',choices=['DEV4096','TUNE','TRAIN','TEST'],default='DEV4096');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();{'publication':lambda:publication(a),'prepare_dev':prepare_dev,'worker':lambda:worker(a),'pool':lambda:pool(a),'merge':lambda:merge(a)}[a.action]()
