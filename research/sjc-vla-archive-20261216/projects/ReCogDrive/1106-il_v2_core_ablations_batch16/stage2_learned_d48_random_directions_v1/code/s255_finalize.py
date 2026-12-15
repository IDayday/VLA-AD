"""All banks retained; construction variation is not training-seed stability."""
from pathlib import Path
import json,sys,datetime,time,resource
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;POOL=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,stamp

def main():
 begin=time.monotonic();cpu=time.process_time();graph=read(ROOT/'resources/TASK_GRAPH_V1.json');rows=[];costs=[]
 for task in graph['tasks']:
  result=read(POOL/'results'/(task+'.json'));assert result['status']=='COMPLETE'
  start=read(POOL/'claims'/task/'STARTED.json');spec=read(POOL/'tasks'/(task+'.json'))
  seconds=(datetime.datetime.fromisoformat(result['time'])-datetime.datetime.fromisoformat(start['time'])).total_seconds()
  costs.append(dict(task=task,wall_seconds=seconds,node=result['node'],gpus=spec['resources']['gpus'],reserved_cpus=spec['resources']['cpus'],allocated_GPU_hours=seconds*spec['resources']['gpus']/3600,reserved_CPU_hours=seconds*spec['resources']['cpus']/3600,engineering_only='real16' in task,no_filler_included=True))
 for model in graph['models']:
  cfg=read(model['config']);accepted=read(B16/'accepted'/(cfg['name']+'.json'));assert accepted['status']=='PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
  metrics=accepted['population_metrics'];scorer=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal';selection=read(scorer/'SELECTION.json')
  assert not selection['uses_TEST'];fixed={};groups=[]
  for pop in ['TRAIN','TUNE','TEST']:
   row=metrics[pop];record=read(row['source']['path']);z=np.load(record['result']['path']);base=z['Base_per_noise'].mean(1);ordinary=z['selected_per_noise'].mean(1);gain=ordinary-base
   assert len(base)=={'TRAIN':85813,'TUNE':17475,'TEST':12146}[pop]
   fixed[pop]=dict(ePDMS=float(ordinary.mean()),Base_ePDMS=float(base.mean()),delta_Base=float(gain.mean()),per_noise=z['selected_per_noise'].mean(0).tolist(),nonBase=int(np.count_nonzero(z['choice'])),frequencies=np.bincount(z['choice'],minlength=33).tolist(),Oracle=next(r for r in accepted['Oracle'] if r['population']==pop))
   for label,take in [('Base<70',base<70),('70<=Base<=90',(base>=70)&(base<=90)),('Base>90',base>90)]:
    groups.append(dict(population=pop,group=label,scenes=int(take.sum()),delta=float(gain[take].mean()) if take.any() else None,contribution=float(gain[take].sum()/len(base)),harmed=int(np.sum(gain[take]<-1e-8)),improved=int(np.sum(gain[take]>1e-8))))
  rows.append(dict(construction_seed=model['construction_seed'],training_seed=20261027,selected_F_epoch=selection['epoch'],A_updates_prefix_and_course=4096,F_updates_selected_prefix=selection['epoch']*1341,F_updates_full_course=5364,A_scene_exposure_prefix_and_course=131072,F_scene_exposure_selected_prefix=selection['epoch']*85813,F_scene_exposure_full_course=343252,config=model['config'],library=model['library'],metrics=fixed,groups=groups,paired_session_TEST_95pct_vs_main=accepted['TEST_session_paired_95pct'],TEST_delta_main=accepted['main_TEST_delta']))
 tests=np.array([r['metrics']['TEST']['ePDMS'] for r in rows]);worst=min(rows,key=lambda r:(r['metrics']['TEST']['ePDMS'],r['construction_seed']))
 data=dict(status='PASS_S255_ALL_THREE_LEARNED_D48_RANDOM_BANKS',time=stamp(),models=rows,costs=costs,TEST_construction_mean=float(tests.mean()),TEST_construction_sample_SD=float(tests.std(ddof=1)),worst_display_seed=worst['construction_seed'],worst_display_uses_one_identity_for_all_metrics=True,
  main_configuration=str(B16/'resources/NEW_BASELINE.json'),original_learned_D48_retained=True,only_directions_randomized=True,physical_RMS_matched=True,single_training_seed_not_three_training_repeats=True,
  report_extremes_are_selection_biased=True,all_TRAIN_TUNE_TEST_complete=True,exact_actual_joint_policy_EC=True,finalization_wall_seconds=time.monotonic()-begin,finalization_CPU_seconds=time.process_time()-cpu)
 atomic(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json',data)
 atomic(ROOT/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json',dict(status='PASS_B16_S255_COMPLETE_WORKFLOW',time=stamp(),models=3,full_populations=True,analysis=str(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json')))
 print('S255_FULL_WORKFLOW_COMPLETE',tests.tolist(),flush=True)
if __name__=='__main__':
 main()
 import subprocess
 report=B16/'stage2_k32_frozen_native_scorer_v1/code/report_additions.py'
 if (B16/'stage2_k32_frozen_native_scorer_v1/acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json').exists():
  subprocess.run([sys.executable,'-u','-B',str(report)],check=True)
  subprocess.run([sys.executable,'-u','-B',str(report.parent/'validate_report.py')],check=True)
