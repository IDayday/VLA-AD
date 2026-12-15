"""Rebuild same-scene GT-assisted pairs on the new synthetic-RL Base, real TRAIN only."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
S6=ROOT/'stage6_repair_after_synthetic_rl'
def prepare():
 check_code();import numpy as np
 source=read(S6/'base/COMPLETE.json');model=read(source['model']['path']);chosen=read(ROOT/'stage5_synthetic_rl/LONG_BASE_SELECTION.json')['best_non_E0'];branch='formal' if chosen['name']=='PURE_SYN' and chosen['updates']==256 else 'long/'+chosen['name'];folder=ROOT/f'stage5_synthetic_rl/evaluation/{branch}/segment{chosen["updates"]//256-1:02d}/formal/TRAIN'
 if branch=='formal':folder=ROOT/f'stage5_synthetic_rl/evaluation/segment00/formal/TRAIN'
 evaluation=read(folder/'COMPLETE.json');pack=np.load(evaluation['result']['path']);indices=pack['indices'];scores=pack['components'][:,0,0]*100;meta=read(NV/'resources/DATA.json');assert set(indices)==set(meta['indices']['TRAIN']);cases=[]
 for i,score in zip(indices,scores):
  if score>=70:continue
  c=dict(meta['rows'][int(i)],population='TRAIN');c.update(baseline_PDMS_S0=float(score),base_case=str(folder/f'cases/{int(i):06d}/COMPLETE.json'));cases.append(c)
 rng=np.random.default_rng(2026111334);rng.shuffle(cases);atomic(S6/'pairs/CASES.json',dict(status='READY_B13_NEW_BASE_TRAIN_FAILURE_PAIRS',time=stamp(),scenes=len(cases),cases=cases,pilot_cases=cases[:96],new_G=ref(S6/'base/COMPLETE.json'),old_pairs_not_reused=True,caps=[.005,.02,.1],steps=24,selection='realTRAIN newBase S0 PDMS<70; actual repaired S0>90 to qualify, five-noise transfer saved'),True)
def optimize(model,case,pool,folder,steps=24,score_function=None):
 import numpy as np,torch
 if (folder/'COMPLETE.json').exists():return
 from b13_strength_collect import score as real_score
 score=score_function or real_score
 begin=time.monotonic();info=model.prepare(case);pending=[];saved=[]
 for cap in [.005,.02,.1]:
  out=folder/f'cap{cap:g}';out.mkdir(parents=True,exist_ok=True);delta=torch.nn.Parameter(torch.zeros(384,device='cuda'));radius=cap*model.z[0,model.mask].norm().item()/float(model.mask.sum())**.5;optimizer=torch.optim.Adam([delta],lr=max(radius/384**.5*.25,1e-6));plans=[];parameters=[];gradients=[];surrogate=[]
  for step in range(steps+1):
   optimizer.zero_grad(set_to_none=True);edited,stat=model.edit(delta,cap);plan=model.predict(edited,case['token']);loss=torch.nn.functional.smooth_l1_loss(plan[:,:2]/plan.new_tensor([40.,10.]),model.target[:,:2]/plan.new_tensor([40.,10.]))+.1*(1-torch.cos(plan[:,2]-model.target[:,2])).mean();assert torch.isfinite(loss)
   if step==0:assert torch.equal(plan.detach(),info['native'])
   if step%4==0 or step==steps:plans.append(plan.detach().cpu().numpy());parameters.append(delta.detach().cpu().numpy().copy());surrogate.append(float(loss.detach()))
   if step<steps:
    loss.backward();assert torch.isfinite(delta.grad).all();gradients.append(float(delta.grad.norm()));optimizer.step()
    with torch.no_grad():delta.mul_(torch.clamp(delta.new_tensor(radius)/delta.norm().clamp_min(1e-12),max=1.))
  artifact=npz(out/'CANDIDATES.npz',parameters=np.array(parameters),trajectories=np.array(plans),GT=model.target.cpu().numpy(),base_mean=model.z[0,model.mask].mean(0).cpu().numpy());records=[dict(arm=f'iteration{j*4}',seed_index=0,trajectory=p.tolist()) for j,p in enumerate(plans)]+[dict(arm='GT_reference_not_executable',seed_index=0,trajectory=model.target.cpu().numpy().tolist())];metric=case['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
  if metric.startswith(old):metric=str(W/metric[len(old):])
  job=dict(token=case['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=model.cfg['scoring'],records=records,row=case);pending.append((cap,out,parameters,plans,gradients,surrogate,artifact,pool.submit(score,job)))
 for cap,out,parameters,plans,gradients,surrogate,artifact,future in pending:
  feedback=future.result(timeout=1800);assert abs(feedback[0]['score']['score']*100-case['baseline_PDMS_S0'])<1e-8;chosen=max(range(len(parameters)),key=lambda j:(feedback[j]['score']['score'],-j));request=torch.tensor(parameters[chosen],device='cuda')
  with torch.no_grad():
   edited,stat=model.edit(request,cap);transfer=np.array([model.predict(edited,case['token'],n).cpu().numpy() for n in range(5)]);assert np.array_equal(transfer[0],plans[chosen]);effective=stat['actual_delta_mean'].cpu().numpy()
  selected=npz(out/'SELECTED.npz',base_mean=model.z[0,model.mask].mean(0).cpu().numpy(),teacher_mean=edited[0,model.mask].mean(0).cpu().numpy(),effective_delta=effective,request_delta=parameters[chosen],trajectories=transfer);value=dict(status='COMPLETE_B13_NEW_BASE_OPTIMIZED_CAP',time=stamp(),cap=cap,steps=steps,selected_index=chosen,selected_PDMS=feedback[chosen]['score']['score']*100,selected=feedback[chosen],feedback=feedback,gradients=gradients,surrogate_losses=surrogate,artifact=artifact,selected_artifact=selected,relative_edit=stat['relative_edit'],base_native_error=info['native_error']);atomic(out/'COMPLETE.json',value,True);saved.append(value)
 model.verify();best=max(saved,key=lambda d:d['selected_PDMS']);metric=case['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
 if metric.startswith(old):metric=str(W/metric[len(old):])
 plans=np.load(best['selected_artifact']['path'])['trajectories'];job=dict(token=case['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=model.cfg['scoring'],records=[dict(arm='fixed_S0_selected',seed_index=n,trajectory=p.tolist()) for n,p in enumerate(plans)],row=case);transfer=pool.submit(score,job).result(timeout=1800);assert abs(transfer[0]['score']['score']*100-best['selected_PDMS'])<1e-8
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_PAIRED_CASE',time=stamp(),index=case['global_index'],token=case['token'],best_cap=best['cap'],best=ref(folder/f'cap{best["cap"]:g}/COMPLETE.json'),high_quality_S0=best['selected_PDMS']>90,transfer=transfer,fit_noise='S0',fixed_repair_S0_S4=True,source=ref(S6/'base/COMPLETE.json'),seconds=time.monotonic()-begin,privileged=True,deployable=False),True)
def worker(a):
 environment(f'newBase_pairs/{a.scope}/{a.rank}');check_code();import torch,numpy as np
 from b13_newbase_model import Model
 from b13_strength_collect import score_init
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;model=Model();manifest=read(S6/'pairs/CASES.json');cases=manifest['cases'][:1] if a.scope=='DSW' else manifest['pilot_cases'][:16] if a.scope=='real16' else manifest['cases'];cases=cases[a.rank::a.world]
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as pool:
  for j,c in enumerate(cases):
   optimize(model,c,pool,S6/'pairs'/a.scope/'cases'/c['token'],steps=4 if a.scope in ['DSW','real16'] else 24);atomic(S6/f'pairs/{a.scope}/workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(cases)))
 atomic(S6/f'pairs/{a.scope}/workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_PAIR_RANK',time=stamp(),scenes=len(cases)),True)
 if a.scope=='DSW':atomic(S6/'pairs/DSW_GATE.json',dict(status='PASS_B13_NEW_BASE_PAIR_DSW',time=stamp(),caps3=True,steps=4),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);a=p.parse_args();prepare() if a.action=='prepare' else worker(a)
