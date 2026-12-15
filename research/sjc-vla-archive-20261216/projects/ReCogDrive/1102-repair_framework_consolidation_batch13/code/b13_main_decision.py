"""Select a reproducible curriculum using full TUNE only; then independently audit all scores."""
from b13_common import *
import argparse
SEEDS=[20261026,20261027,20261028]
def choose():
 check_code();import numpy as np
 values={c:[] for c in ['DIRECT3','TWO_TO_THREE']};sources=[]
 for course in values:
  for seed in SEEDS:
   run=ROOT/f'stage1_workflow/scorers/{course}_S{seed}/formal';assert read(run/'COMPLETE.json')['no_historical_learned_init'];d=read(run/'SELECTION.json');assert not d['uses_TEST'];values[course].append(d['TUNE_PDMS']);sources.append(ref(run/'SELECTION.json'))
 gap=np.array(values['DIRECT3'])-np.array(values['TWO_TO_THREE']);chosen='DIRECT3' if gap.mean()>=-.10 and gap.min()>=-.15 else 'TWO_TO_THREE'
 atomic(ROOT/'stage1_workflow/COURSE_SELECTION.json',dict(status='FROZEN_B13_COURSE_FROM_THREE_SEED_TUNE',time=stamp(),course=chosen,seeds=SEEDS,TUNE=values,mean_direct_minus_curriculum=float(gap.mean()),paired_seed_differences=gap.tolist(),decision_rule='Prefer direct3 within 0.10 mean TUNE margin and no individual seed worse by 0.15; otherwise retain two-to-three.',TEST_read_for_decision=False,source=sources,extra_task_calibration_in_main_recipe=False,strength_selection_pending=True,does_not_claim_statistical_equivalence=True),True);print('B13_MAIN_COURSE_FROZEN',chosen,values,flush=True)
def accept():
 check_code();import numpy as np
 s8=W/'1028-drivor_trajectory_selection_batch8/stage2';meta=read(s8/'manifests/DATA.json');raw=np.load(s8.parent/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');rows=[]
 assert read(ROOT/'stage1_workflow/COURSE_SELECTION.json')['TEST_read_for_decision'] is False
 for course in ['DIRECT3','TWO_TO_THREE']:
  for seed in SEEDS:
   name=f'{course}_S{seed}';run=ROOT/f'stage1_workflow/scorers/{name}/formal';main=read(run/'SELECTION.json')['epoch'];scores=[]
   for epoch in range(5):scores.append((read(run/f'epoch{epoch}/evaluation/TUNE/COMPLETE.json')['PDMS'],-epoch))
   assert main==-max(scores)[1]
   for epoch in sorted({main,4}):
    for pop in (['TRAIN','TUNE','TEST'] if epoch==main else ['TUNE','TEST']):
     path=run/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';d=read(path);z=np.load(d['result']['path']);ids=z['indices'];choice=z['scores'].argmax(1);assert set(ids)==set(meta['indices'][pop]) and len(ids)==len(meta['indices'][pop]);assert np.array_equal(choice,z['choice']);true=np.array(raw[ids,choice,:,0])*100;assert abs(true.mean()-d['PDMS'])<1e-5 and np.max(np.abs(true-z['selected_per_noise']))<1e-5;assert d['choice_fixed_for_S0_S4'] and not d['engineering_only'];rows.append(dict(course=course,seed=seed,epoch=epoch,population=pop,role='TUNE_MAIN' if main==epoch else 'COMMON_LAST',scenes=len(ids),PDMS=float(true.mean()),Base_PDMS=d['Base_PDMS'],delta=d['delta'],source=ref(path)))
   for epoch in range(1,5):
    p=ROOT/f'stage1_workflow/runs/{name}/formal/epoch{epoch}';d=read(p/'COMPLETE.json');assert d['exposed']==32768 and not d['engineering_only'];assert len({read(p/f'rank{k:02d}_FINAL.json')['weights_sha256'] for k in range(16)})==1
 summary=[]
 for course in ['DIRECT3','TWO_TO_THREE']:
  for pop in ['TRAIN','TUNE','TEST']:
   chosen=[r for r in rows if r['course']==course and r['population']==pop and r['role']=='TUNE_MAIN'];assert len(chosen)==3;values=np.array([r['PDMS'] for r in chosen]);summary.append(dict(course=course,population=pop,PDMS_mean=float(values.mean()),PDMS_seed_SD=float(values.std(ddof=1)),per_seed=values.tolist(),delta_mean=float(np.mean([r['delta'] for r in chosen]))))
 atomic(ROOT/'stage1_workflow/THREE_SEED_ACCEPTANCE.json',dict(status='PASS_B13_V1_THREE_SEED_REPRODUCIBLE_COURSES',time=stamp(),rows=rows,summary=summary,course_selection=ref(ROOT/'stage1_workflow/COURSE_SELECTION.json'),all_feedback_recomputed=True,no_historical_learned_initialization=True,all_new_training_real_only=True,non_CEM=True,lambda_fixed=1.),True);print('B13_THREE_SEED_COURSES_ACCEPTED',summary,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['choose','accept']);a=p.parse_args();globals()[a.action]()
