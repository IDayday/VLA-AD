"""A7: fixed native DrivoR scores actual S0 candidates, never trains or calibrates."""
from pathlib import Path
import os,sys,json,time,math,argparse,subprocess,hashlib,datetime
import numpy as np
R=Path(__file__).resolve().parents[1];C=R/'frozen/train_v1';sys.path.insert(0,str(C))
from b13_common import environment,read,ref,atomic,NV,W

def progress(done,total,phase):
 if os.environ.get('COMPUTE_POOL_RUN_DIR'):
  sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress as p;p(done,total,phase)
def worker(a):
 environment('b16_A7/'+a.branch+'/'+a.scope+'/'+str(a.rank),'drivor')
 import torch
 from b8s2_model_v1 import native_parts,KEYS
 assert torch.cuda.device_count()==1;torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 base=read(R/f'resources/{a.branch}_BASELINE.json');cfg=read(base['config']['path']);feedback=read(cfg['feedback']);parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
 meta=read(NV/'resources/DATA.json');ids=np.arange(len(meta['rows'])) if a.scope=='formal' else np.concatenate([meta['indices'][p][:16] for p in ['TRAIN','TUNE','TEST']]);ids=ids[a.rank::a.world]
 trajectory=np.load(feedback['arrays']['trajectories'],mmap_mode='r');scene_root=W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1';scene=np.load(scene_root/'scene.npy',mmap_mode='r');ego=np.load(scene_root/'ego.npy',mmap_mode='r')
 out=R/f'native_actual/{a.branch}/{a.scope}/rank{a.rank:02d}';out.mkdir(parents=True,exist_ok=False);scores=[];logits=[]
 with torch.inference_mode():
  for start in range(0,len(ids),128):
   ii=ids[start:start+128];plan=torch.tensor(np.array(trajectory[ii,:,0]),device='cuda');q=parts['position'](plan.flatten(-2));sc=torch.tensor(np.array(scene[ii,:16]),device='cuda');eg=torch.tensor(np.array(ego[ii]),device='cuda');h=parts['attention'](q,sc)+eg;value=torch.stack([parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
   nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(value).unbind(-1);v=10*nc+13*dac+6*ddc+torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.);scores.append(v.cpu().numpy());logits.append(value.cpu().numpy());atomic(out/'LIVE.json',dict(done=min(start+128,len(ids)),total=len(ids)))
 path=out/'SCORES.npz';np.savez(path,indices=ids,scores=np.concatenate(scores),logits=np.concatenate(logits));atomic(out/'COMPLETE.json',dict(status='COMPLETE_B16_A7_NATIVE_S0_REAL_TRAJECTORIES_RANK',scenes=len(ids),arrays=ref(path),native_weights_unmodified=True,front_only=True,uses_only_S0_for_choice=True))

def smoke(a):
 environment('b16_A7_native_G_smoke')
 sys.path[:0]=['/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit']
 import torch
 from b13_il_library import Inputs,head
 from b10_driver_teacher import sample_chain
 assert torch.cuda.device_count()==1
 torch.set_num_threads(1);base=read(R/f'resources/{a.branch}_BASELINE.json');cfg=read(base['config']['path']);proof=read(cfg['feedback']);plans=np.load(proof['arrays']['trajectories'],mmap_mode='r');delta=np.load(cfg['delta_path'],mmap_mode='r');teacher=np.load(proof['teacher_final']['path']);inputs=Inputs(base['driver_conditions']['path']);g=head();meta=read(NV/'resources/DATA.json');checks=[]
 for i in teacher['indices'][:2]:
  i=int(i);d=inputs.one(i);z=torch.tensor(d['z'],device='cuda')[None];mask=torch.tensor(d['mask'],device='cuda')[None,:,None].float();aux=torch.tensor(d['aux'],device='cuda')[None]
  for k in [0,1,base['K']]:
   with torch.inference_mode():p=sample_chain(g,z+mask*torch.tensor(np.array(delta[i,k]),device='cuda')[None,None],aux,meta['rows'][i]['token'],noise=0)[1]
   error=float(abs(p.cpu().numpy()-plans[i,k,0]).max());assert error<2e-4;checks.append(dict(index=i,candidate=k,actual_native_G_S0_error=error))
 del g;torch.cuda.empty_cache();worker(argparse.Namespace(branch=a.branch,scope='DSW_v1',rank=0,world=1))
 atomic(R/f'resources/{a.branch}_A7_DSW_GATE.json',dict(status='PASS_B16_A7_DSW_ACTUAL_G_AND_NATIVE_SCORER',checks=checks,scenes=48,native_weight_source=ref('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth'),no_training=True));print('B16_A7_DSW_PASS',flush=True)

def launch(a):
 devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
 out=R/f'native_actual/{a.branch}/{a.scope}/launch';out.mkdir(parents=True,exist_ok=False);jobs=[]
 try:
  for rank,device in enumerate(devices):
   log=(out/f'rank{rank:02d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--branch',a.branch,'--scope',a.scope,'--rank',str(rank),'--world','16'];jobs.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log))
  while any(p.poll() is None for p,_ in jobs):
   assert all(p.poll() in [None,0] for p,_ in jobs)
   done=0
   for rank in range(16):
    live=out.parent/f'rank{rank:02d}/LIVE.json'
    if live.exists():done+=read(live)['done']
   progress(done,115434 if a.scope=='formal' else 48,'A7_native_actual_scoring');time.sleep(5)
  assert all(p.returncode==0 for p,_ in jobs)
  merge(a)
 finally:
  for p,_ in jobs:
   if p.poll() is None:p.terminate()
  for p,log in jobs:
   try:p.wait(timeout=30)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   log.close()

def merge(a):
 from b13_v2_policy_math import compose
 root=R/f'native_actual/{a.branch}/{a.scope}';packs=[np.load(read(root/f'rank{rank:02d}/COMPLETE.json')['arrays']['path']) for rank in range(16)];ids=np.concatenate([p['indices'] for p in packs]);scores=np.concatenate([p['scores'] for p in packs]);logits=np.concatenate([p['logits'] for p in packs]);order=np.argsort(ids);ids=ids[order];scores=scores[order];logits=logits[order];assert len(ids)==len(set(ids.tolist()))
 if a.scope!='formal':
  d=np.load(read(R/f'native_actual/{a.branch}/DSW_v1/rank00/COMPLETE.json')['arrays']['path']);ix=np.argsort(d['indices']);assert np.array_equal(ids,d['indices'][ix]);error=float(abs(scores-d['scores'][ix]).max());assert error<.001 and np.array_equal(scores.argmax(1),d['scores'][ix].argmax(1));atomic(R/f'resources/{a.branch}_A7_REAL16_GATE.json',dict(status='PASS_B16_A7_REAL16_NATIVE_SCORER',scenes=len(ids),maximum_score_error=error,DSW_choices_exact=True,FP32_batch_shape_rounding_recorded=True,functional_choice_gate=True));return
 assert np.array_equal(ids,np.arange(115434));base=read(R/f'resources/{a.branch}_BASELINE.json');cfg=read(base['config']['path']);fb=read(cfg['feedback']);terms=np.load(fb['arrays']['terms'],mmap_mode='r');edges=np.load(fb['arrays']['edge'],mmap_mode='r');previous=np.load(fb['previous']);meta=read(NV/'resources/DATA.json');rows=[]
 for pop in ['TRAIN','TUNE','TEST']:
  ii=np.array(meta['indices'][pop]);choice=scores[ii].argmax(1);lookup={int(i):j for j,i in enumerate(ii)};prior=np.array([lookup.get(int(previous[i]),-1) for i in ii]);truth=compose(np.array(terms[ii]),np.array(edges[ii]),prior,choice);baseline=compose(np.array(terms[ii]),np.array(edges[ii]),prior,np.zeros(len(ii),np.int64));p=root/pop/'RESULTS.npz';p.parent.mkdir(exist_ok=True);np.savez(p,indices=ii,scores=scores[ii],component_logits=logits[ii],choice=choice,selected_per_noise=truth,Base_per_noise=baseline);rows.append(dict(population=pop,scenes=len(ii),ePDMS=float(truth.mean()),Base_ePDMS=float(baseline.mean()),delta=float((truth-baseline).mean()),result=ref(p)))
 atomic(root/'COMPLETE.json',dict(status='COMPLETE_B16_A7_FULL_NATIVE_ACTUAL_TRAJECTORY_SCORING',rows=rows,feedback=ref(cfg['feedback']),ordinary=True,noise_choice='S0 only, fixed expert S0-S4',no_training_or_TUNE_calibration=True,native_comfort_head_not_retrained_to_history_comfort=True));print('B16_A7_COMPLETE',[(r['population'],r['ePDMS']) for r in rows],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker','launch']);p.add_argument('--branch',default='OLD');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);a=p.parse_args();globals()[a.action](a)
