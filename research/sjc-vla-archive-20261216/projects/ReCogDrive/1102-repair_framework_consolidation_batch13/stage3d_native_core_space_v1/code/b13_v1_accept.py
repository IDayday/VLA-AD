"""Independent mainline coverage, initialization and cached true-feedback verification."""
from b13_common import *
import argparse
def initialization():
 environment('v1_initialization_audit');check_code();import torch,numpy as np
 from b13_v1_core import Data,make_model,B10,S8
 data=Data();model=make_model(read(ROOT/'configs/core/DIRECT3_S20261026.json'));parameters=[dict(name=k,shape=list(v.shape),parameters=v.numel(),trainable=v.requires_grad) for k,v in model.named_parameters()];assert torch.count_nonzero(model.bridge['noise'].weight)==0
 atomic(ROOT/'stage0_sources/INITIALIZATIONS.json',dict(status='PASS_B13_DECLARED_MAIN_INITIALIZATIONS',time=stamp(),behavior_initialization=read(B10/'shared_assets/driver_head/COMPLETE.json'),scorer_checkpoint=ref(Path('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth')),auxiliary_parameters=parameters,zero_noise_adapter=True,actual_G_separate_frozen=True,source_pretraining_data_not_reaudited=True,new_B13_training_real_only=True),True)
 populations={p:set(data.meta['indices'][p]) for p in ['TRAIN','TUNE','TEST']};sessions={p:set(np.asarray(data.meta['sessions'])[list(ix)].tolist()) for p,ix in populations.items()};checks=[]
 for a,b in [('TRAIN','TUNE'),('TRAIN','TEST'),('TUNE','TEST')]:
  assert not populations[a]&populations[b] and not sessions[a]&sessions[b],(a,b);checks.append(dict(left=a,right=b,index_overlap=0,session_overlap=0))
 atomic(ROOT/'stage0_sources/MODEL_AND_DATA_SPLITS.json',dict(status='PASS_B13_ORDINARY_SESSION_SPLITS',time=stamp(),source=ref(S8/'manifests/DATA.json'),populations={p:dict(scenes=len(populations[p]),sessions=len(sessions[p])) for p in populations},checks=checks,behavior_training_scenes=len(data.ids),all_behavior_training_in_TRAIN=True,teacher_target='native G final denoising state at S0; not mean trajectory'),True)
 print('B13_MAIN_INITIALIZATIONS_AND_SPLITS_PASS',flush=True)
def smoke():
 check_code();r=ROOT/'stage1_workflow';a=read(r/'predictions/DIRECT3_S20261026/real16_r005/COMPLETE.json');b=read(r/'scorers/DIRECT3_S20261026/DSW_r005b/COMPLETE.json');assert a['engineering_only'] and a['scenes']==48 and b['engineering_only'];ranks=[read(r/f'predictions/DIRECT3_S20261026/real16_r005/rank{k:02d}/COMPLETE.json') for k in range(16)];assert all(v['scenes']>0 for v in ranks)
 atomic(r/'PREDICTION_AND_SCORER_GATE.json',dict(status='PASS_B13_V1_PREDICTION_AND_SCORER',time=stamp(),actual_16_prediction_ranks_nonempty=True,scorer_DSW_native_init_gradient=True,prediction=ref(r/'predictions/DIRECT3_S20261026/real16_r005/COMPLETE.json'),scorer=ref(r/'scorers/DIRECT3_S20261026/DSW_r005b/COMPLETE.json')),True);print('B13_MAIN_PREDICTION_SCORER_GATE_PASS',flush=True)
def acceptance():
 check_code();import numpy as np
 r=ROOT/'stage1_workflow';s8=W/'1028-drivor_trajectory_selection_batch8/stage2';meta=read(s8/'manifests/DATA.json');raw=np.load(s8.parent/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');rows=[]
 for course in ['DIRECT3','TWO_TO_THREE']:
  name=course+'_S20261026';run=r/'scorers'/name/'formal';done=read(run/'COMPLETE.json');assert not done['engineering_only'] and done['no_historical_learned_init'];main=done['main_epoch'];curve=[]
  for e in range(5):
   rr=read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json');curve.append((rr['PDMS'],-e))
  assert main==-max(curve)[1] and read(run/'SELECTION.json')['uses_TEST'] is False
  for epoch in sorted({main,4}):
   for pop in (['TRAIN','TUNE','TEST'] if epoch==main else ['TUNE','TEST']):
    path=run/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';d=read(path);assert d['ordinary'] and d['choice_fixed_for_S0_S4'] and not d['engineering_only'];z=np.load(d['result']['path']);ids=z['indices'];assert len(ids)==len(meta['indices'][pop]) and set(ids)==set(meta['indices'][pop]);choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice']);v=np.array(raw[ids,choice,:,0])*100;assert np.max(np.abs(v-z['selected_per_noise']))<1e-5;value=v.mean(1);assert np.max(np.abs(value-z['selected_PDMS']))<1e-4 and abs(value.mean()-d['PDMS'])<1e-4
    rows.append(dict(course=course,population=pop,scenes=len(ids),epoch=epoch,role='TUNE_MAIN' if epoch==main else 'COMMON_LAST',PDMS=float(value.mean()),Base_PDMS=d['Base_PDMS'],delta=float(value.mean()-d['Base_PDMS']),per_noise_PDMS=v.mean(0).tolist(),source=ref(path)))
  for epoch in range(1,5):
   ep=r/'runs'/name/f'formal/epoch{epoch}';d=read(ep/'COMPLETE.json');assert not d['engineering_only'] and d['exposed']==32768;assert len({read(ep/f'rank{k:02d}_FINAL.json')['weights_sha256'] for k in range(16)})==1
 atomic(r/'ACCEPTANCE.json',dict(status='PASS_B13_V1_FIRST_SEED_CORE_COMPARISON',time=stamp(),rows=rows,three_seed_claim=False,workflow_fixed=False,all_population_coverage=True,all_actual_feedback_independently_recomputed=True,IL_v2_formal_transfer_not_started=True),True);print('B13_FIRST_SEED_MAINLINE_ACCEPTED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['initialization','smoke','acceptance']);a=p.parse_args();globals()[a.action]()
