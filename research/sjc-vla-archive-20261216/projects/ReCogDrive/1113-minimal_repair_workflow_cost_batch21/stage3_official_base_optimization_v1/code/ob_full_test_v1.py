"""Full-TEST component/decision/G5 replay, reusing unchanged upstream features."""
from ob_common_v1 import *
import argparse,subprocess,math


def downstream(model,z,mask,aux,scene,ego,token):
 import torch
 import b11_e2e_runtime as native
 from b8s2_model_v1 import KEYS
 delta=model.constant_delta;draws=native.noise(token)
 model.proxy_cache.set_context(mask,delta);model.proxy_cache.affine=True;model.proxy_cache.begin(True)
 out=model.model(dict(z=z,mask=mask,aux=aux,delta=delta,probe=draws[None]));model.proxy_cache.end()
 q=model.parts['position'](out['trajectory'].flatten(-2))
 h=model.parts['attention'](q,scene)+ego
 logits=torch.stack([model.parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
 nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
 weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
 scores=10*nc+13*dac+6*ddc+weighted;choice=scores[0].argmax()
 branch=z+mask[:,:,None].float()*delta.index_select(1,choice.reshape(1))
 plans=[]
 for n in range(5):
  final,_=native.chain(model.head,branch,aux,draws if n==0 else native.noise(token,n),model.head_cache,True)
  plans.append(final[0].detach().cpu().numpy())
 return dict(choice=int(choice),logits=logits[0].detach().cpu().numpy(),scores=scores[0].detach().cpu().numpy(),
  trajectories=__import__('numpy').asarray(plans),A_trajectories=out['trajectory'][0].detach().cpu().numpy(),queries=q.detach().cpu().numpy())


def make(kind):
 setup('full_TEST_'+kind)
 if kind=='graph':
  from ob_main_graph_v1 import make_runtime
  return make_runtime()
 from runtime_perf import Runtime
 return Runtime(read(S2/'manifests/PROTOCOL.json')['entries']['K32_MAIN'])


def close(model,kind):
 if kind=='graph':
  from ob_main_graph_v1 import close_runtime
  close_runtime(model)
 else:model.pool.shutdown(wait=True)


def DSW(a):
 import torch,numpy as np,fcntl
 lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 model=make(a.kind)
 from runtime_perf import payload
 p=read(S2/'manifests/PROTOCOL.json');cases={c['index']:c for c in p['cases']};rows=[]
 with torch.no_grad():
  for i in [p['main_indices'][j] for j in [0,1,32,127]]:
   c=cases[i];raw=model.run(payload(c),variant='affine',keep=True);last=model.last
   values={k:last[k].cuda() for k in ['z','mask','aux','scene','ego']}
   predicted=downstream(model,**values,token=c['token']);assert raw['choice']==predicted['choice']
   error=float(abs(np.asarray(raw['trajectory'])-predicted['trajectories'][0]).max());assert error<2e-4
   assert float(abs(predicted['scores']-last['scores'].numpy()[0]).max())<2e-4
   rows.append(dict(index=i,choice=raw['choice'],stage_vs_raw_trajectory_error=error))
 save(ROOT/f'acceptance/DSW_FULL_TEST_STAGE_{a.kind.upper()}_V1.json',dict(status='PASS_S3_DOWNSTREAM_REPLAY_MATCHES_RAW_PATH',time=stamp(),kind=a.kind,rows=rows,
  upstream_unchanged_only_correctness_features_reused=True,no_feature_cache_input_to_latency_measurement=True))
 close(model,a.kind);print('B21_S3_STAGE_ONLY_RAW_PARITY',a.kind,flush=True)


def worker(a):
 import torch,numpy as np
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 model=make(a.kind)
 from b13_il_library import Inputs
 cfg=read(read(S2/'manifests/PROTOCOL.json')['entries']['K32_MAIN']['config']['path']);inputs=Inputs(cfg['driver_conditions'])
 proof=read(X/'workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/TEST/COMPLETE.json')
 with np.load(proof['result']['path']) as archive:gold={k:archive[k].copy() for k in ['indices','choice','scores','component_logits']}
 meta=read(W/'1102-navsim_v2_epdms_evaluation/resources/DATA.json');indices=gold['indices'].copy();assert np.array_equal(indices,np.sort(meta['indices']['TEST']))
 s8=W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1';scenes=np.load(s8/'scene.npy',mmap_mode='r');egos=np.load(s8/'ego.npy',mmap_mode='r')
 feedback=read(cfg['feedback']);reference=np.load(feedback['arrays']['trajectories'],mmap_mode='r')
 folder=ROOT/'full_TEST'/a.kind/f'rank{a.rank:02}';folder.mkdir(parents=True,exist_ok=False);rows=[];plans=[];logits=[];scores=[];Aplans=[]
 ids=indices[a.rank::a.world]
 with torch.no_grad():
  for offset,i in enumerate(ids):
   i=int(i);j=int(np.searchsorted(indices,i));item=inputs.one(i)
   values={k:torch.tensor(item[k],device='cuda')[None] for k in ['z','mask','aux']}
   scene=torch.tensor(np.asarray(scenes[i,:16]),device='cuda')[None];ego=torch.tensor(np.asarray(egos[i]),device='cuda')[None]
   out=downstream(model,**values,scene=scene,ego=ego,token=meta['rows'][i]['token'])
   expected=np.asarray(reference[i,int(gold['choice'][j])]);error=float(abs(out['trajectories']-expected).max())
   row=dict(index=i,choice=out['choice'],reference_choice=int(gold['choice'][j]),choice_exact=out['choice']==int(gold['choice'][j]),
    maximum_final_trajectory_error=error,final_trajectories_bitwise_equal=bool(np.array_equal(out['trajectories'],expected)),
    maximum_score_error=float(abs(out['scores']-gold['scores'][j]).max()),maximum_logit_error=float(abs(out['logits']-gold['component_logits'][j]).max()))
   rows.append(row);plans.append(out['trajectories']);logits.append(out['logits']);scores.append(out['scores']);Aplans.append(out['A_trajectories'])
   if offset%16==0:save(folder/'LIVE.json',dict(time=stamp(),done=offset+1,total=len(ids),changed_choices=sum(not v['choice_exact'] for v in rows)),replace=True)
 path=folder/'ACTUAL.npz'
 with path.open('xb') as f:np.savez(f,indices=ids,choices=[v['choice'] for v in rows],trajectories=np.asarray(plans),logits=np.asarray(logits),scores=np.asarray(scores),A_trajectories=np.asarray(Aplans))
 save(folder/'COMPLETE.json',dict(status='COLLECTED_S3_FULL_TEST_REPLAY_REQUIRES_SCIENTIFIC_ACCEPTANCE',time=stamp(),rows=rows,arrays=ref(path),kind=a.kind,rank=a.rank,world=a.world,
  scores_source=ref(X/'workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/TEST/COMPLETE.json'),
  cached_unchanged_VLM_DINO_for_correctness_not_latency=True,original_G_all_five_noises_actually_executed=True))
 close(model,a.kind);print('B21_S3_FULL_TEST_RANK',a.kind,a.rank,len(rows),flush=True)


def launch(a):
 assert read(ROOT/f'acceptance/DSW_FULL_TEST_STAGE_{a.kind.upper()}_V1.json')['status'].startswith('PASS')
 devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0));assert len(devices)==16 and len(cpus)>=128
 folder=ROOT/'full_TEST'/a.kind/'launcher';folder.mkdir(parents=True,exist_ok=False);jobs=[]
 try:
  for rank,device in enumerate(devices):
   log=(folder/f'rank{rank:02}.log').open('x');own=cpus[rank*8:(rank+1)*8]
   def pin(allowed=own):os.sched_setaffinity(0,allowed)
   jobs.append((subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--kind',a.kind,'--rank',str(rank),'--world','16'],stdout=log,stderr=subprocess.STDOUT,preexec_fn=pin,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1')),log,rank))
  while any(c.poll() is None for c,_,_ in jobs):
   bad=[(rank,c.returncode) for c,_,rank in jobs if c.poll() not in [None,0]];assert not bad,bad
   done=0
   for _,_,rank in jobs:
    root=folder.parent/f'rank{rank:02}'
    if (root/'COMPLETE.json').exists():done+=len(read(root/'COMPLETE.json')['rows'])
    elif (root/'LIVE.json').exists():done+=read(root/'LIVE.json')['done']
   progress(done,12146,'S3_full_TEST_equivalence_'+a.kind);time.sleep(15)
  assert all(c.returncode==0 for c,_,_ in jobs)
  rows=[]
  for _,_,rank in jobs:rows+=read(folder.parent/f'rank{rank:02}/COMPLETE.json')['rows']
  save(folder.parent/'COMPLETE.json',dict(status='COLLECTED_S3_FULL_TEST_ALL_16_REPLAYS_AWAIT_ACCEPTANCE',time=stamp(),kind=a.kind,scenes=len(rows),choice_changes=sum(not v['choice_exact'] for v in rows),
   maximum_final_trajectory_error=max(v['maximum_final_trajectory_error'] for v in rows),all_final_trajectories_bitwise_equal=all(v['final_trajectories_bitwise_equal'] for v in rows),
   sources=[ref(folder.parent/f'rank{rank:02}/COMPLETE.json') for _,_,rank in jobs]))
 finally:
  for c,_,_ in jobs:
   if c.poll() is None:c.terminate()
  for c,log,_ in jobs:c.wait();log.close()


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['DSW','worker','launch']);p.add_argument('--kind',choices=['reference','graph'],default='reference');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args();globals()[a.action](a)
