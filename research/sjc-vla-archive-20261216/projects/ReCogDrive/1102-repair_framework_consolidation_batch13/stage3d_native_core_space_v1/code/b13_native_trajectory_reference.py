"""Fixed original DrivoR reference on the frozen main library. No adaptation or search."""
from b13_common import *
import argparse
BASE=ROOT/'stage3_ablations/NATIVE_TRAJECTORY_REFERENCE'
def worker(a):
 environment('native_reference/'+a.scope+'/'+a.view,'drivor');check_code();import torch,numpy as np
 from b8s2_model_v1 import native_parts,KEYS,proxy
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert read(ROOT/'stage1_workflow/WORKFLOW_SPEC.json')['lambda_fixed']==1.5;proof=read(ROOT/'stage2_strength/L15/merged/COMPLETE.json');plans=np.load(proof['trajectories']['path'],mmap_mode='r');truth=np.load(proof['components']['path'],mmap_mode='r');meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');ids=np.arange(115434) if a.scope=='formal' else np.array([i for pop in ['TRAIN','TUNE','TEST'] for i in meta['indices'][pop][:4]]);parts,_=native_parts();parts.cuda().eval().requires_grad_(False);s8=W/'1028-drivor_trajectory_selection_batch8/stage2';scenes=np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r');egos=np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r');scores=[];start=time.monotonic()
 with torch.inference_mode():
  for st in range(0,len(ids),64):
   ii=ids[st:st+64];scene=torch.tensor(np.array(scenes[ii,:16 if a.view=='front' else 64]),device='cuda');ego=torch.tensor(np.array(egos[ii]),device='cuda');values=[]
   for n in range(5):
    q=parts['position'](torch.tensor(np.array(plans[ii,:,n]),device='cuda').flatten(2));h=parts['attention'](q,scene)+ego;logits=torch.stack([parts['heads'][key](h).squeeze(-1) for key in KEYS],-1);values.append(proxy(logits).cpu().numpy())
   scores.append(np.stack(values,1));atomic(BASE/f'{a.scope}/{a.view}/LIVE.json',dict(time=stamp(),done=min(st+64,len(ids)),total=len(ids),seconds=time.monotonic()-start))
 scores=np.concatenate(scores);assert scores.shape==(len(ids),5,9) and np.isfinite(scores).all();s0=scores[:,0].argmax(1);mean=scores.mean(1).argmax(1);actual=np.array(truth[ids,...,0])*100;rows=[];groups=[('engineering12',np.ones(len(ids),bool))] if a.scope!='formal' else [(pop,np.isin(ids,meta['indices'][pop])) for pop in ['TRAIN','TUNE','TEST']]
 for label,mask in groups:
  for name,choice in [('S0_fixed_scene',s0),('mean5_predictions_fixed_scene',mean)]:
   chosen=actual[np.arange(len(ids)),choice];baseline=actual[:,0];oracle=actual.mean(2).max(1);assert np.all(chosen.mean(1)<=oracle+1e-8);rows.append(dict(view=a.view,population=label,scenes=int(mask.sum()),decision=name,PDMS=float(chosen[mask].mean()),Base_PDMS=float(baseline[mask].mean()),delta=float((chosen[mask]-baseline[mask]).mean()),requires_actual_candidate_generations=9 if name=='S0_fixed_scene' else 45,fixed_choice_all5noises=True))
 result=npz(BASE/f'{a.scope}/{a.view}/RESULTS.npz',indices=ids,predicted_scores=scores,S0_choice=s0,mean5_choice=mean);atomic(BASE/f'{a.scope}/{a.view}/COMPLETE.json',dict(status='COMPLETE_B13_FROZEN_NATIVE_TRAJECTORY_REFERENCE',time=stamp(),view=a.view,rows=rows,result=result,library=ref(ROOT/'stage2_strength/L15/merged/COMPLETE.json'),scorer_initialization='official unadapted DrivoR Nav1 release',front_unadapted_crop_diagnostic=a.view=='front',no_training_or_new_trajectory_generation=True,not_internal_route_method=True),True)
def gate():
 check_code();p=read(BASE/'DSW/front/COMPLETE.json');assert len(p['rows'])==2 and all(r['scenes']==12 for r in p['rows']);atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_NATIVE_TRAJECTORY_REFERENCE_DSW',time=stamp(),same_main_library=True,source=ref(BASE/'DSW/front/COMPLETE.json')),True)
def pack():
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=2;children=[];out=BASE/'launches';out.mkdir(parents=True,exist_ok=True)
 for j,view in enumerate(['front','four']):
  log=(out/(view+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--view',view],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,view))
 errors=[]
 for child,log,view in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(view=view,returncode=rc))
 assert not errors,errors;rows=[]
 for view in ['front','four']:rows+=read(BASE/f'formal/{view}/COMPLETE.json')['rows']
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_MATCHED_LIBRARY_FIXED_NATIVE_TRAJECTORY_REFERENCE',time=stamp(),rows=rows,same_main_dose_and_candidates=True,no_real_trajectory_route_research_reopened=True,front_crop_not_front_adapted_strong_teacher=True,S0_is_matched_single_probe_protocol=True,mean5_predictions_requires45actual_candidates_not_deployment_main=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','gate','pack']);p.add_argument('--scope',default='formal');p.add_argument('--view',default='front',choices=['front','four']);a=p.parse_args();worker(a) if a.action=='worker' else gate() if a.action=='gate' else pack()
