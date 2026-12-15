"""Bounded GT-guided IL interface optimization, checkpoints selected by actual v2."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
def optimize(model,case,pool,out,steps=24,caps=(.005,.02,.1),initial_requests=None,lr_factor=.25):
 import torch,numpy as np
 done=out/'COMPLETE.json'
 if done.exists():return read(done)
 assert case['population']=='TRAIN';info=model.prepare(case);out.mkdir(parents=True,exist_ok=True)
 base_np=info['native'].cpu().numpy();saved=[];pending=[];begin=time.monotonic()
 for cap in caps:
  path=out/f'cap{cap:g}';result=path/'COMPLETE.json'
  if result.exists():saved.append(read(result));continue
  z=model.z;radius=cap*z[0,model.mask].norm().item()/float(model.mask.sum())**.5;initial=torch.zeros(384,device='cuda') if initial_requests is None else torch.as_tensor(initial_requests[cap],device='cuda').clone();assert initial.shape==(384,) and torch.isfinite(initial).all();delta=torch.nn.Parameter(initial);optimizer=torch.optim.Adam([delta],lr=max(radius/384**.5*lr_factor,1e-6));parameters=[];records=[];gradients=[]
  for step in range(steps+1):
   optimizer.zero_grad(set_to_none=True);edited,stat=model.edit(delta,cap);plan=model.predict(edited,case['token']);assert torch.isfinite(plan).all()
   if step==0 and initial_requests is None:assert torch.equal(plan.detach(),info['native'])
   scales=plan.new_tensor([40.,10.]);loss=torch.nn.functional.smooth_l1_loss(plan[:,:2]/scales,model.target[:,:2]/scales)+.1*(1-torch.cos(plan[:,2]-model.target[:,2])).mean();assert torch.isfinite(loss)
   if step%4==0 or step==steps:
    records.append(dict(arm=f'iteration{step}',noise=0,trajectory=plan.detach().cpu().numpy(),surrogate=float(loss.detach()),relative_edit=stat['relative_edit']));parameters.append(delta.detach().cpu().numpy().copy())
   if step<steps:
    loss.backward();assert delta.grad is not None and torch.isfinite(delta.grad).all();gradients.append(float(delta.grad.norm()));optimizer.step()
    with torch.no_grad():delta.mul_(torch.clamp(delta.new_tensor(radius)/delta.norm().clamp_min(1e-12),max=1.))
  artifact=npz(path/'CANDIDATES.npz',parameters=np.asarray(parameters),trajectories=np.asarray([r['trajectory'] for r in records]),GT=model.target.cpu().numpy(),base_mean=z[0,model.mask].mean(0).cpu().numpy())
  from b13_v2_metric import score
  job=dict(case=case,records=[dict(arm=r['arm'],noise=0,trajectory=r['trajectory']) for r in records]+[dict(arm='GT_reference_not_executable',noise=0,trajectory=model.target.cpu().numpy()),dict(arm='Base_reference',noise=0,trajectory=base_np)])
  pending.append((path,cap,records,parameters,gradients,artifact,pool.submit(score,job)))
 for path,cap,records,parameters,gradients,artifact,future in pending:
  scored=future.result(timeout=1800);baseline=scored[-1];assert abs(baseline['conditional_ePDMS']-case['baseline_ePDMS_S0'])<1e-8,(case['token'],baseline,case['baseline_ePDMS_S0']);assert abs(baseline['population_marginal_scaled'])<1e-9
  chosen=max(range(len(parameters)),key=lambda j:(scored[j]['selection_objective'],-j));delta=torch.as_tensor(parameters[chosen],device='cuda')
  with torch.no_grad():
   edited,stat=model.edit(delta,cap);plans=np.asarray([model.predict(edited,case['token'],n).cpu().numpy() for n in range(5)]);assert np.array_equal(plans[0],records[chosen]['trajectory']);shift=stat['actual_delta_mean'].cpu().numpy();states=dict(base_mean=model.z[0,model.mask].mean(0).cpu().numpy(),teacher_mean=edited[0,model.mask].mean(0).cpu().numpy(),effective_delta=shift,request_delta=parameters[chosen],trajectories=plans)
  selected=npz(path/'SELECTED.npz',**states);value=dict(status='COMPLETE_B13_IL_V2_OPTIMIZED_CAP',time=stamp(),token=case['token'],global_index=case['global_index'],cap=cap,steps=steps,selected_index=chosen,selected=scored[chosen],scores=scored,gradients=gradients,artifact=artifact,selected_artifact=selected,source_features=info['feature'],base_native_error=info['native_error'],relative_edit=stat['relative_edit'],surrogate_losses=[r['surrogate'] for r in records],fit_noise='S0 only',transfer_trajectories_S0_S4_saved=True,transfer_scores_pending=True,privileged=True,deployable=False)
  atomic(path/'COMPLETE.json',value,True);saved.append(value)
 model.verify();best=max(saved,key=lambda d:d['selected']['selection_objective']);value=dict(status='COMPLETE_B13_IL_V2_PAIRED_CASE',time=stamp(),token=case['token'],global_index=case['global_index'],model=ref(IL/'resources/MODEL.json'),best_cap=best['cap'],best=ref(out/f'cap{best["cap"]:g}/COMPLETE.json'),high_quality_S0=bool(best['selected']['conditional_ePDMS']>90 and best['selected']['population_marginal_scaled']>0),seconds=time.monotonic()-begin,caps=[ref(out/f'cap{v["cap"]:g}/COMPLETE.json') for v in saved]);atomic(done,value,True);return value
def transfer(case,pool,out):
 done=out/'TRANSFER.json'
 if done.exists():return read(done)
 import numpy as np
 from b13_v2_metric import score
 selected=read(read(out/'COMPLETE.json')['best']['path']);plans=np.load(selected['selected_artifact']['path'])['trajectories'];records=[dict(arm='same_S0_selected_repair',noise=n,trajectory=plans[n]) for n in range(5)];scores=pool.submit(score,dict(case=case,records=records)).result(timeout=1800)
 assert abs(scores[0]['selection_objective']-selected['selected']['selection_objective'])<1e-9
 value=dict(status='COMPLETE_B13_IL_PAIRED_TRANSFER',time=stamp(),token=case['token'],selected=ref(out/'COMPLETE.json'),scores=scores,conditional_ePDMS_mean5=float(np.mean([r['conditional_ePDMS'] for r in scores])),marginal_mean5=float(np.mean([r['population_marginal_scaled'] for r in scores])),S0_selection_unchanged=True);atomic(done,value,True);return value
def main(a):
 environment('pairs/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 assert torch.cuda.device_count()==1;torch.set_num_threads(1)
 from b13_il_model import Model
 model=Model()
 if a.action=='smoke':
  meta=read(NV/'resources/DATA.json');i=sorted(meta['indices']['TRAIN'])[a.rank];case=dict(meta['rows'][i],population='TRAIN');info=model.prepare(case);delta=torch.nn.Parameter(torch.zeros(384,device='cuda'));edited,_=model.edit(delta,.02);p=model.predict(edited,case['token']);assert torch.equal(p.detach(),info['native']);loss=((p-model.target)/p.new_tensor([40,10,1])).square().mean();loss.backward();assert torch.isfinite(delta.grad).all() and delta.grad.norm()>0;model.verify()
  atomic(RUN/f'engineering/{a.scope}/rank{a.rank:03d}/COMPLETE.json',dict(status='PASS_B13_IL_GRADIENT_SMOKE',time=stamp(),index=i,token=case['token'],model=model.identity,native_error=info['native_error'],gradient=float(delta.grad.norm()),loss=float(loss.detach()),post_width=384,padding_unedited=True),True);print('B13_IL_GRADIENT_PASS',i,float(delta.grad.norm()),flush=True);return
 data=read(RUN/'pairs/CASES.json');cases=data['pilot_cases'] if a.scope=='pilot' else data['cases'];cases=cases[a.rank::a.world];out=RUN/f'pairs/workers/{a.scope}/rank{a.rank:03d}';begin=time.monotonic();rows=[]
 from b13_v2_metric import initialize
 with concurrent.futures.ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
  for case in cases:
   folder=RUN/'pairs/cases'/case['token'];row=optimize(model,case,pool,folder);transfer(case,pool,folder);rows.append(row);atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(cases),seconds=time.monotonic()-begin,last=case['token']))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_PAIR_RANK',time=stamp(),scenes=len(rows),tokens=[r['token'] for r in rows],scope=a.scope),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker']);p.add_argument('--scope',default='DSW');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);main(p.parse_args())
