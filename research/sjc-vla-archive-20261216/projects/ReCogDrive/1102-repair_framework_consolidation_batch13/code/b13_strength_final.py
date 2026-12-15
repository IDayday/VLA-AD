"""Freeze the dose by three-seed TUNE, then audit/report every complete matched model."""
from b13_common import *
SEEDS=[20261026,20261027,20261028]
def main():
 check_code();import numpy as np
 course=read(ROOT/'stage1_workflow/COURSE_SELECTION.json')['course'];models=[];groups={}
 for dose,factor in [('L1',1.),('L15',1.5),('L2',2.)]:
  groups[dose]=[]
  for seed in SEEDS:
   name=f'{course}_S{seed}' if dose=='L1' else f'MAIN_{dose}_S{seed}';cfg=ROOT/f'configs/core/{name}.json' if dose=='L1' else ROOT/f'configs/strength/{dose}_S{seed}.json';configuration=read(cfg);assert configuration['course']==course and configuration['lambda_fixed']==factor and configuration['seed']==seed;run=ROOT/f'stage1_workflow/scorers/{name}/formal';d=read(run/'COMPLETE.json');assert not d['engineering_only'];selected=read(run/'SELECTION.json');assert not selected['uses_TEST'];curves=[(read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json')['PDMS'],-e) for e in range(5)];assert selected['epoch']==-max(curves)[1];row=dict(dose=dose,lambda_fixed=factor,seed=seed,name=name,config=ref(cfg),epoch=selected['epoch'],TUNE_PDMS=selected['TUNE_PDMS'],scorer=ref(run/f'epoch{selected["epoch"]}/weights.pt'),auxiliary=ref(ROOT/f'stage1_workflow/runs/{name}/formal/epoch4/weights.pt'));groups[dose].append(row);models.append(row)
 means={k:float(np.mean([r['TUNE_PDMS'] for r in v])) for k,v in groups.items()};chosen=max(means,key=lambda k:(means[k],-groups[k][0]['lambda_fixed']));representative=max(groups[chosen],key=lambda r:(r['TUNE_PDMS'],-r['seed']));decision=dict(status='FROZEN_B13_MAIN_METHOD_BY_FULL_TUNE',time=stamp(),course=course,chosen_dose=chosen,lambda_fixed=groups[chosen][0]['lambda_fixed'],mean_TUNE_PDMS=means,representative=representative,models=models,TEST_used_to_choose=False,all_new_training_real_only=True,non_CEM=True,online='single front, A3 proxy nine candidates then one selected original G run',protocol='fixed S0 probe decision reused across S0-S4')
 selection=ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'
 if selection.exists():
  old=read(selection)
  for k in ['course','chosen_dose','lambda_fixed','mean_TUNE_PDMS','models']:assert old[k]==decision[k]
 else:atomic(selection,decision,True)
 s8=W/'1028-drivor_trajectory_selection_batch8/stage2';meta=read(s8/'manifests/DATA.json');results=[]
 for model in models:
  cfg=read(model['config']['path']);raw=np.load(cfg.get('components_path',str(s8.parent/'analysis/true_feedback/D_C8_original/COMPONENTS.npy')),mmap_mode='r');run=ROOT/f'stage1_workflow/scorers/{model["name"]}/formal'
  for pop in ['TRAIN','TUNE','TEST']:
   path=run/f'epoch{model["epoch"]}/evaluation/{pop}/COMPLETE.json';d=read(path);z=np.load(d['result']['path']);ids=z['indices'];assert len(ids)==len(meta['indices'][pop]) and set(ids)==set(meta['indices'][pop]);choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice']);true=np.array(raw[ids,choice,:,0])*100;base=np.array(raw[ids,0,:,0]).mean(1)*100;values=true.mean(1);assert abs(values.mean()-d['PDMS'])<1e-5 and np.max(np.abs(true-z['selected_per_noise']))<1e-5;delta=values-base;bands=[]
   for label,mask in [('failure',base<70),('middle',(base>=70)&(base<=90)),('high',base>90)]:
    bands.append(dict(group=label,scenes=int(mask.sum()),delta=float(delta[mask].mean()),contribution=float(delta[mask].sum()/len(ids)),harm_fraction=float((delta[mask]<-1e-6).mean())))
   results.append(dict(dose=model['dose'],seed=model['seed'],name=model['name'],population=pop,scenes=len(ids),PDMS=float(values.mean()),Base_PDMS=float(base.mean()),delta=float(delta.mean()),choice_coverage=float((choice>0).mean()),bands=bands,source=ref(path)))
 summary=[]
 for dose in groups:
  for pop in ['TRAIN','TUNE','TEST']:
   rows=[r for r in results if r['dose']==dose and r['population']==pop];vals=np.array([r['PDMS'] for r in rows]);assert len(vals)==3;summary.append(dict(dose=dose,population=pop,PDMS_mean=float(vals.mean()),seed_SD=float(vals.std(ddof=1)),delta_mean=float(np.mean([r['delta'] for r in rows])),per_seed=vals.tolist()))
 atomic(ROOT/'stage2_strength/ACCEPTANCE.json',dict(status='PASS_B13_CLEAN_MAIN_WORKFLOW_THREE_DOSES_THREE_SEEDS',time=stamp(),selection=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'),summary=summary,results=results,all_real_feedback_independently_recomputed=True,no_new_branch_required_for_delivery=True),True);print('B13_MAIN_METHOD_ACCEPTED',chosen,summary,flush=True)
if __name__=='__main__':main()
