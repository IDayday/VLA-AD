"""Independent full-array IL/v2 verification and TUNE-only shortlist; no TEST-based decisions."""
from b13_common import *
import argparse
BASE=RUN/'workflow'
def check_model(cfg,*,accepted_K=None,config_path=None):
 import numpy as np
 from b13_v2_policy_math import compose
 name=cfg['name'];run=BASE/'scorers'/name/'formal';done=read(run/'COMPLETE.json');assert done['status']=='COMPLETE_B13_IL_CORE_SCORER' and not done['engineering_only'];selection=read(run/'SELECTION.json');curves=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];best=max(curves,key=lambda d:(d['ePDMS'],-d['epoch']));assert selection['epoch']==best['epoch']==done['main_epoch'] and not selection['uses_TEST'];provenance=read(run/'INITIALIZATION.json');assert provenance['no_historical_learned_init'] and provenance['views']=='current front only' and provenance['no_new_component_heads'];assert cfg['K'] in ([7,8,9,10] if accepted_K is None else accepted_K) and cfg['lambda_fixed'] in [1.,1.5,2.]
 prediction=read(BASE/'predictions'/name/'formal/COMPLETE.json');assert prediction['scenes']==115434 and not prediction['engineering_only'];assert sha(prediction['model']['path'])==prediction['model']['sha256']
 for epoch in range(1,5):
  p=BASE/'runs'/name/f'formal/epoch{epoch}';d=read(p/'COMPLETE.json');assert d['exposed']==32768 and not d['engineering_only'] and d['calls']==3;rank=[read(p/f'rank{r:02d}_FINAL.json') for r in range(16)];assert len({r['weights_sha256'] for r in rank})==1;assert any(t['gradient']>0 for t in d['trace']);scorer=read(run/f'epoch{epoch}/COMPLETE.json');assert scorer['exposed']==85813 and any(t['gradient']>0 for t in scorer['trace'])
 feedback=read(cfg['feedback']);paths=feedback['arrays'];terms=np.load(paths['terms'],mmap_mode='r');edges=np.load(paths['edge'],mmap_mode='r');previous=np.load(feedback['previous']);meta=read(NV/'resources/DATA.json');rows=[]
 for epoch in sorted({best['epoch'],4}):
  for pop in ['TRAIN','TUNE','TEST']:
   p=run/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json'
   if pop=='TRAIN' and epoch!=best['epoch']:continue
   d=read(p);z=np.load(d['result']['path']);ids=np.array(meta['indices'][pop]);assert np.array_equal(z['indices'],ids);assert z['scores'].shape==(len(ids),cfg['K']+1) and z['component_logits'].shape==(len(ids),cfg['K']+1,6);assert np.isfinite(z['scores']).all() and np.isfinite(z['component_logits']).all();assert np.array_equal(z['choice'],z['scores'].argmax(1));lookup={int(i):j for j,i in enumerate(ids)};prev=np.array([lookup.get(int(previous[i]),-1) for i in ids]);score=compose(terms[ids],edges[ids],prev,z['choice']);base=compose(terms[ids],edges[ids],prev,np.zeros(len(ids),np.int64));assert abs(score-z['selected_per_noise']).max()<1e-10 and abs(base-z['Base_per_noise']).max()<1e-10;assert abs(float(score.mean())-d['ePDMS'])<1e-10 and abs(float((score-base).mean())-d['delta'])<1e-10;baseline=read(IL/f'summary/{pop}/COMPLETE.json');reference=float(np.mean([r['ePDMS'] for r in baseline['rows']])) if all('ePDMS' in r for r in baseline['rows']) else None
   if reference is None:reference=read(IL/f'audit/{pop}/COMPLETE.json')['IL']
   assert abs(float(base.mean())-reference)<1e-8,(name,pop,float(base.mean()),reference);rows.append(dict(population=pop,epoch=epoch,main=epoch==best['epoch'],ePDMS=d['ePDMS'],Base_ePDMS=float(base.mean()),delta=d['delta'],source=ref(p)))
 declared_config=Path(config_path) if config_path is not None else ROOT/f'configs/IL_v2/K{cfg["K"]}_{"L1" if cfg["lambda_fixed"]==1. else "L15" if cfg["lambda_fixed"]==1.5 else "L2"}_S{cfg["seed"]}.json'
 return dict(name=name,K=cfg['K'],dose=cfg['lambda_fixed'],seed=cfg['seed'],epoch=best['epoch'],TUNE_ePDMS=best['ePDMS'],rows=rows,config=ref(declared_config))
def first():
 check_code();models=[]
 for k in [7,8,9,10]:
  for label in ['L1','L15','L2']:models.append(check_model(read(ROOT/f'configs/IL_v2/K{k}_{label}_S20261026.json')))
 ordered=sorted(models,key=lambda d:(-d['TUNE_ePDMS'],d['K'],d['dose']));shortlist=ordered[:2]
 if len(ordered)>2 and ordered[0]['TUNE_ePDMS']-ordered[2]['TUNE_ePDMS']<=.05:shortlist.append(ordered[2])
 atomic(BASE/'FIRST_SEED_ACCEPTANCE.json',dict(status='PASS_B13_IL_ALL12_FIRST_SEED_FULL_DELIVERY',time=stamp(),models=models,all_115434_predictions=True,full_TRAIN_TUNE_TEST=True,exact_policy_EC_independently_recomputed=True,all_fits_real_TRAIN_only=True,held_tests_not_virgin_benchmark=True),True);atomic(BASE/'SHORTLIST.json',dict(status='FROZEN_B13_IL_REPEAT_SHORTLIST_BY_TUNE',time=stamp(),models=[dict(K=m['K'],dose=m['dose'],first_seed_name=m['name'],TUNE_ePDMS=m['TUNE_ePDMS']) for m in shortlist],uses_TEST=False,rule='top2 fullTUNE firstseed, plus third if within0.05 ofbest; shortlist limited by budget, not claim globalhyperparameteroptimality',all12_TEST_observations_retained=True),True)
def partial(K):
 check_code();assert K in [7,8,9,10];models=[check_model(read(ROOT/f'configs/IL_v2/K{K}_{label}_S20261026.json')) for label in ['L1','L15','L2']];atomic(BASE/f'PER_K_ACCEPTANCE_K{K}.json',dict(status='PASS_B13_IL_THREE_STRENGTHS_PARTIAL_DELIVERY',time=stamp(),K=K,models=models,full_TRAIN_TUNE_TEST=True,exact_policy_EC_independently_recomputed=True,no_global_configuration_selection_yet=True,does_not_cancel_other_K_or_repeats=True),True)
def final():
 check_code();import numpy as np
 short=read(BASE/'SHORTLIST.json');groups=[]
 for item in short['models']:
  k=item['K'];dose=item['dose'];label='L1' if dose==1. else 'L15' if dose==1.5 else 'L2';models=[check_model(read(ROOT/f'configs/IL_v2/K{k}_{label}_S{s}.json')) for s in [20261026,20261027,20261028]];stats={}
  for pop in ['TRAIN','TUNE','TEST']:
   values=np.array([next(r['ePDMS'] for r in model['rows'] if r['main'] and r['population']==pop) for model in models]);base=next(r['Base_ePDMS'] for r in models[0]['rows'] if r['main'] and r['population']==pop);stats[pop]=dict(mean=float(values.mean()),training_seed_SD=float(values.std(ddof=1)),values=values.tolist(),Base_ePDMS=base,delta=float(values.mean()-base))
  groups.append(dict(K=k,dose=dose,models=models,statistics=stats))
 best=max(groups,key=lambda d:(d['statistics']['TUNE']['mean'],-d['K']));representative=max(best['models'],key=lambda d:d['TUNE_ePDMS']);atomic(BASE/'FINAL_ACCEPTANCE.json',dict(status='PASS_B13_IL_MATCHED_WORKFLOW_REPEATED_FULL_EVALUATION',time=stamp(),groups=groups,all_recomputed_from_true_selected_policy=True,all_first_seed_configurations_source=ref(BASE/'FIRST_SEED_ACCEPTANCE.json')),True);atomic(BASE/'MAIN_SELECTION.json',dict(status='FROZEN_B13_IL_MAIN_WORKFLOW_BY_REPEATED_TUNE',time=stamp(),K=best['K'],dose=best['dose'],representative=representative['name'],representative_config=representative['config'],statistics=best['statistics'],uses_TEST=False,criterion='highest three-seed fullTUNE mean among predeclared shortlist; representative by TUNE',single_front=True,Base='original IL',six_heads_only=True,two_stage_transfer_not_yet_evaluated=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['first','final','partial']);p.add_argument('--K',type=int);a=p.parse_args();partial(a.K) if a.action=='partial' else first() if a.action=='first' else final()
