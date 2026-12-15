"""Independent complete-workflow acceptance after actual synthetic-RL continuation."""
from b13_common import *
S6=ROOT/'stage6_repair_after_synthetic_rl'
def main():
 check_code();import numpy as np
 base=read(S6/'base/COMPLETE.json');selection=read(ROOT/'stage5_synthetic_rl/LONG_BASE_SELECTION.json');assert selection['must_run_repair_workflow_even_if_no_Base_gain'] and selection['all_configurations_received3072updates'];assert selection['best_non_E0']['updates']>0
 m=read(S6/'library/merged/COMPLETE.json');assert m['scenes']==115434;truth=np.load(m['components_path'],mmap_mode='r');assert truth.shape==(115434,9,5,7);meta=read(NV/'resources/DATA.json');workflow=S6/'workflow';models=[]
 for seed in [20261026,20261027,20261028]:
  p=ROOT/f'configs/continued_RL/S{seed}.json';cfg=read(p);name=cfg['name'];assert cfg['base_family']=='CONTINUED_RL' and cfg['native_head_source']==str(S6/'base/COMPLETE.json') and cfg['independent_new_pairs_and_experts'] and cfg['no_synthetic_in_repair_training'] and cfg['course']=='DIRECT3' and cfg['lambda_fixed']==1.5
  run=workflow/'scorers'/name/'formal';done=read(run/'COMPLETE.json');assert not done['engineering_only'] and done['no_historical_learned_init'];initial=read(run/'INITIALIZATION.json');assert initial['no_historical_learned_init'] and initial['base_family']=='CONTINUED_RL' and initial['native_head_source']==cfg['native_head_source'] and initial['views']=='current front only'
  pred=read(workflow/'predictions'/name/'formal/COMPLETE.json');assert pred['scenes']==115434 and not pred['engineering_only'];assert sha(pred['model']['path'])==pred['model']['sha256']
  curve=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];best=max(curve,key=lambda r:(r['PDMS'],-r['epoch']));assert done['main_epoch']==best['epoch'] and not read(run/'SELECTION.json')['uses_TEST'];rows=[]
  for epoch in range(1,5):
   folder=workflow/'runs'/name/f'formal/epoch{epoch}';d=read(folder/'COMPLETE.json');assert not d['engineering_only'] and d['exposed']==32768 and d['calls']==3;assert len({read(folder/f'rank{r:02d}_FINAL.json')['weights_sha256'] for r in range(16)})==1;assert any(t['gradient']>0 for t in d['trace'])
  for epoch in sorted({best['epoch'],4}):
   for pop in ['TRAIN','TUNE','TEST']:
    if pop=='TRAIN' and epoch!=best['epoch']:continue
    ep=run/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';d=read(ep);z=np.load(d['result']['path']);ids=np.array(meta['indices'][pop]);assert set(ids.tolist())==set(z['indices'].tolist()) and len(ids)==len(z['indices']);ids=z['indices'];assert np.array_equal(z['scores'].argmax(1),z['choice']);assert z['scores'].shape==(len(ids),9) and np.isfinite(z['scores']).all();actual=np.array(truth[ids,z['choice'],:,0])*100;current_base=np.array(truth[ids,0,:,0])*100;assert np.max(abs(actual-z['selected_per_noise']))<1e-5 and np.max(abs(actual.mean(1)-z['selected_PDMS']))<1e-4;assert abs(float(actual.mean())-d['PDMS'])<1e-4 and abs(float(current_base.mean())-d['Base_PDMS'])<1e-4
    source_base=base['results'][pop];assert abs(float(current_base.mean())-source_base['PDMS'])<1e-4
    rows.append(dict(population=pop,epoch=epoch,main=epoch==best['epoch'],PDMS=float(actual.mean()),continued_Base_PDMS=float(current_base.mean()),repair_gain=float((actual-current_base).mean()),source=ref(ep)))
  models.append(dict(name=name,seed=seed,epoch=best['epoch'],TUNE_PDMS=best['PDMS'],rows=rows,config=ref(p)))
 stats={}
 for pop in ['TRAIN','TUNE','TEST']:
  selected=[next(r for r in model['rows'] if r['main'] and r['population']==pop) for model in models];v=np.array([r['PDMS'] for r in selected]);b=selected[0]['continued_Base_PDMS'];stats[pop]=dict(mean=float(v.mean()),training_seed_SD=float(v.std(ddof=1)),values=v.tolist(),continued_Base_PDMS=b,repair_gain=float(v.mean()-b))
 representative=max(models,key=lambda r:r['TUNE_PDMS']);atomic(workflow/'ACCEPTANCE.json',dict(status='PASS_B13_CONTINUED_RL_REBUILT_COMPLETE_METHOD',time=stamp(),models=models,statistics=stats,selected_actual_continued_RL=selection['best_non_E0'],all_configurations_adequate_RL_budget=True,new_Base_source=ref(S6/'base/COMPLETE.json'),new_library_source=ref(S6/'library/BANK_SELECTION.json'),no_old_pairs_or_experts_reused=True,original_frozen_observation_cache_reused=True,repair_template=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json'),no_equal_budget_pure_real_RL_control=True,limited_claim='complementarity with a declared synthetic-RL continued Base; not causal synthetic-vs-extra-real training advantage'),True);atomic(workflow/'MAIN_SELECTION.json',dict(status='FROZEN_B13_CONTINUED_RL_REPAIR_BY_TUNE',time=stamp(),representative=representative['name'],config=representative['config'],uses_TEST=False,statistics=stats),True)
if __name__=='__main__':main()
