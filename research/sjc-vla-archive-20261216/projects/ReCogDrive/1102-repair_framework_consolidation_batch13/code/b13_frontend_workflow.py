"""Queue-gated front-end construction and fresh native-initialized A/FH workflows."""
from b13_common import *
from b13_frontend_fit import BASE
import argparse

def fit_pack(a):
 check_code();folder=BASE/'libraries'/a.library/'fit_launch';folder.mkdir(parents=True,exist_ok=True);children=[]
 for fold in [-1,0,1,2,3,4]:
  log=(folder/f'fold{fold}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_frontend_fit.py'),'fit','--library',a.library,'--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((child,log,fold))
 errors=[]
 for child,log,fold in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(fold=fold,returncode=rc))
 assert not errors,errors;atomic(BASE/'libraries'/a.library/'COMPLETE.json',dict(status='FITTED_B13_FRONT_END_SIX_FOLD_PROPOSALS',time=stamp(),library=a.library,folds=[ref(BASE/'libraries'/a.library/f'fold{f}/COMPLETE.json') for f in [-1,0,1,2,3,4]]),True)

def prepare_workflow(a):
 check_code();source=BASE/'feedback'/a.library/'merged/COMPLETE.json';d=read(source);assert d['scenes']==115434;seeds=[20261026,20261027,20261028] if a.library.startswith(('E1_','R6_')) else [20261026];configs=[]
 for seed in seeds:
  p=ROOT/f'configs/frontend_end_to_end/{a.library}_S{seed}.json';cfg=dict(name=f'FRONT_{a.library}_S{seed}',base_family='FRONT_CONTROL',K=8,course='DIRECT3',seed=seed,epochs=4,global_batch=32,learning_rate=1e-5,reset_optimizer_at=[1,3],lambda_fixed=1.5,view='current front only',no_CEM=True,no_synthetic=True,workflow_root=str(BASE/'workflow'),driver_conditions=str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json'),native_head_source=str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json'),behavior_teacher=str(source),delta_path=d['delta_path'],trajectory_path=d['trajectory_path'],components_path=d['components_path'],delta_multiplier=1.,initialization='original RL native G and zero noise adapter; original native DrivoR FH, independently reset',library=a.library,own_true_feedback=ref(source),template=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json'),same_training_budget_and_validation_rule=True);atomic(p,cfg,True);configs.append(str(p))
 atomic(BASE/'workflow/configurations'/a.library/'COMPLETE.json',dict(status='READY_B13_FRONT_END_FRESH_WORKFLOW_CONFIGS',time=stamp(),library=a.library,configs=configs,own_feedback=ref(source),no_old_scorer_reused=True),True)

def auxiliary_gate(a):
 check_code();cfg=read(ROOT/f'configs/frontend_end_to_end/{a.library}_S20261026.json');run=BASE/'workflow/runs'/cfg['name']/'real16';d=read(run/'COMPLETE.json');assert d['engineering_only'];checks=[]
 for epoch in range(1,5):
  done=read(run/f'epoch{epoch}/COMPLETE.json');ranks=[read(run/f'epoch{epoch}/rank{r:02d}_FINAL.json') for r in range(16)];assert len({r['weights_sha256'] for r in ranks})==1 and done['calls']==3 and any(t['gradient']>0 for t in done['trace']);exposure=[read(run/f'epoch{epoch}/rank{r:02d}_EXPOSURE.json') for r in range(16)];assert len({i for r in exposure for i in r['indices']})==32;checks.append(dict(epoch=epoch,calls=3,ranks=16,distinct_first_batch=32))
 atomic(BASE/'workflow/engineering'/a.library/'REAL16_GATE.json',dict(status='PASS_B13_FRONT_END_FRESH_AUXILIARY_REAL16',time=stamp(),library=a.library,checks=checks,not_formal_training=True),True)

def score_pack(a):
 check_code();configs=read(BASE/'workflow/configurations'/a.library/'COMPLETE.json')['configs'];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=len(configs);folder=BASE/'workflow/score_packs'/a.library;folder.mkdir(parents=True,exist_ok=True);children=[]
 for j,path in enumerate(configs):
  cfg=read(path);assert read(BASE/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434;log=(folder/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',path],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
 errors=[]
 for child,log,name in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(name=name,returncode=rc))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_FRONT_END_FRESH_SCORER_PACK',time=stamp(),library=a.library,models=[r[2] for r in children],one_training_per_GPU=True),True)

def accept(a):
 check_code();import numpy as np
 cfgs=read(BASE/'workflow/configurations'/a.library/'COMPLETE.json')['configs'];manifest=read(BASE/'FEEDBACK_CASES.json');feedback=read(BASE/'feedback'/a.library/'merged/COMPLETE.json');raw=np.load(feedback['components_path'],mmap_mode='r');rows=[]
 for path in cfgs:
  cfg=read(path);folder=BASE/'workflow/scorers'/cfg['name']/'formal';done=read(folder/'COMPLETE.json');assert not done['engineering_only'];selection=read(folder/'SELECTION.json');epoch=done['main_epoch'];assert epoch==selection['epoch'];validation=[read(folder/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];assert epoch==max(validation,key=lambda r:(r['PDMS'],-r['epoch']))['epoch'];populations=[]
  for pop in ['TRAIN','TUNE','TEST']:
   receipt=folder/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';d=read(receipt);z=np.load(d['result']['path']);ids=z['indices'];assert np.array_equal(ids,np.array(manifest['indices'][pop]));choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice']);selected=np.asarray(raw[ids,choice,:,0])*100;baseline=np.asarray(raw[ids,0,:,0])*100;assert np.max(abs(selected-z['selected_per_noise']))<1e-10 and abs(selected.mean()-d['PDMS'])<1e-10;oracle=np.asarray(raw[ids,...,0]).mean(2).max(1)*100;populations.append(dict(population=pop,scenes=len(ids),PDMS=float(selected.mean()),Base_PDMS=float(baseline.mean()),delta=float((selected-baseline).mean()),Oracle_PDMS=float(oracle.mean()),Oracle_gap=float(oracle.mean()-selected.mean()),source=ref(receipt)))
  rows.append(dict(library=a.library,seed=cfg['seed'],selected_epoch=epoch,uses_TEST_for_selection=False,rows=populations,config=ref(path)))
 atomic(BASE/'acceptance'/a.library/'COMPLETE.json',dict(status='PASS_B13_FRONT_END_END_TO_END_LIBRARY',time=stamp(),library=a.library,models=rows,own_candidate_feedback=True,fresh_initialization=True,full_TRAIN_TUNE_TEST=True,choice_fixed_S0_S4=True,random_bank_not_cherry_picked=True),True);print('FRONT_END_ORDINARY_ACCEPTED',a.library,flush=True)

def dispatch():
 check_code();code=Path(__file__).parent;items=read(BASE/'LIBRARIES.json')['libraries'];tasks=[];prefix='b13_r065_front';IL_needs=[need(RUN/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_IL_MATCHED_WORKFLOW_REPEATED_FULL_EVALUATION'),need(RUN/'navhard_transfer/ACCEPTANCE.json','PASS_B13_IL_COMPLETE_FROZEN_METHOD_TWO_STAGE_TRANSFER'),need(RUN/'workflow/official_aggregation_replay/ACCEPTANCE.json','PASS_B13_IL_FULL_SELECTED_POLICY_STOCK_OFFICIAL_REPLAY')]
 # These exact status strings are asserted against their producer source before submission.
 for producer,status in [('b13_il_accept.py',IL_needs[0]['status']),('b13_il_navhard_score.py',IL_needs[1]['status']),('b13_il_official_replay.py',IL_needs[2]['status'])]:assert status in (code/producer).read_text()
 for item in items:
  name=item['name'];fixed=item['group'] in ['R6','E4_RANDOM_D48'];common=list(IL_needs)
  if not fixed:
   tasks.append(submit(prefix+'_'+name+'_fit',code/'b13_frontend_workflow.py',['fit_pack','--library',name],cpu=32,needs=common,priority=42));fit=BASE/'libraries'/name/'COMPLETE.json';tasks.append(submit(prefix+'_'+name+'_OOF_DSW',code/'b13_frontend_feedback.py',['worker','--library',name,'--scope','DSW_OOF'],gpu=1,cpu=8,needs=common+[need(fit,'FITTED_B13_FRONT_END_SIX_FOLD_PROPOSALS')],priority=43));tasks.append(submit(prefix+'_'+name+'_OOF_real16',code/'b13_frontend_feedback.py',['pool','--library',name,'--scope','real16OOF','--world',64],gpu=16,cpu=112,needs=common+[need(BASE/'feedback'/name/'DSW_OOF_GATE.json','PASS_B13_FRONT_END_FEEDBACK_DSW')],priority=44));tasks.append(submit(prefix+'_'+name+'_OOF_gate',code/'b13_frontend_feedback.py',['gate','--library',name,'--scope','real16OOF'],cpu=12,needs=[need(BASE/'feedback'/name/'real16OOF/pools/00/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL')],priority=41))
   for q in range(2):tasks.append(submit(prefix+'_'+name+f'_OOF{q}',code/'b13_frontend_feedback.py',['pool','--library',name,'--scope','OOF','--pool',q,'--world',128],gpu=16,cpu=112,needs=common+[need(BASE/'feedback'/name/'real16OOF_GATE.json','PASS_B13_FRONT_END_TRUE_FEEDBACK_REAL16')],priority=45))
   tasks.append(submit(prefix+'_'+name+'_select',code/'b13_frontend_feedback.py',['select','--library',name,'--world',128],cpu=24,needs=[need(BASE/'feedback'/name/f'OOF/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL') for q in range(2)],priority=40));common+=[need(BASE/'feedback'/name/'BANK_SELECTION.json','FROZEN_B13_FRONT_END_OPERATOR_BANK')]
  else:common+=[need(BASE/'fixed_native/COMPLETE.json','READY_B13_EXACT_R6_AND_RANDOM_IN_NATIVE_D48')]
  tasks.append(submit(prefix+'_'+name+'_full_real16',code/'b13_frontend_feedback.py',['pool','--library',name,'--scope','real16','--world',64],gpu=16,cpu=112,needs=common,priority=46));tasks.append(submit(prefix+'_'+name+'_full_gate',code/'b13_frontend_feedback.py',['gate','--library',name,'--scope','real16'],cpu=12,needs=[need(BASE/'feedback'/name/'real16/pools/00/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL')],priority=41))
  for q in range(4):tasks.append(submit(prefix+'_'+name+f'_full{q}',code/'b13_frontend_feedback.py',['pool','--library',name,'--pool',q,'--world',256],gpu=16,cpu=112,needs=common+[need(BASE/'feedback'/name/'real16_GATE.json','PASS_B13_FRONT_END_TRUE_FEEDBACK_REAL16')],priority=47))
  tasks.append(submit(prefix+'_'+name+'_merge',code/'b13_frontend_feedback.py',['merge','--library',name,'--world',256],cpu=24,needs=[need(BASE/'feedback'/name/f'full/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_FRONT_END_FEEDBACK_POOL') for q in range(4)],priority=40));tasks.append(submit(prefix+'_'+name+'_workflow',code/'b13_frontend_workflow.py',['prepare_workflow','--library',name],cpu=8,needs=[need(BASE/'feedback'/name/'merged/COMPLETE.json','COMPLETE_B13_FRONT_END_FULL_TRUE_BEHAVIOR')],priority=40));cfg_ready=BASE/'workflow/configurations'/name/'COMPLETE.json';first_cfg=ROOT/f'configs/frontend_end_to_end/{name}_S20261026.json'
  tasks.append(submit(prefix+'_'+name+'_A_real16',code/'b13_v1_launch.py',['launch','--config',first_cfg,'--scope','real16','--steps',2],gpu=16,cpu=80,needs=[need(cfg_ready,'READY_B13_FRONT_END_FRESH_WORKFLOW_CONFIGS'),need(BASE/'engineering/AUX_FACTORY_DSW_GATE.json','PASS_B13_FRONT_CONTROL_SAME_NATIVE_INITIALIZATION_DSW')],priority=43));tasks.append(submit(prefix+'_'+name+'_A_gate',code/'b13_frontend_workflow.py',['auxiliary_gate','--library',name],cpu=12,needs=[need(BASE/'workflow/runs'/f'FRONT_{name}_S20261026'/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=40));seeds=[20261026,20261027,20261028] if item['group'] in ['E1','R6'] else [20261026];predictions=[]
  for seed in seeds:
   cfg=ROOT/f'configs/frontend_end_to_end/{name}_S{seed}.json';model=f'FRONT_{name}_S{seed}';tasks.append(submit(prefix+'_'+name+f'_S{seed}_A',code/'b13_v1_launch.py',['launch','--config',cfg],gpu=16,cpu=80,needs=[need(BASE/'workflow/engineering'/name/'REAL16_GATE.json','PASS_B13_FRONT_END_FRESH_AUXILIARY_REAL16')],priority=48));tasks.append(submit(prefix+'_'+name+f'_S{seed}_prediction',code/'b13_v1_prediction.py',['pool','--config',cfg,'--world',16],gpu=16,cpu=80,needs=[need(BASE/'workflow/runs'/model/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=49));predictions.append(need(BASE/'workflow/predictions'/model/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
  tasks.append(submit(prefix+'_'+name+'_FH',code/'b13_frontend_workflow.py',['score_pack','--library',name],gpu=len(seeds),cpu=24,needs=predictions,priority=50));tasks.append(submit(prefix+'_'+name+'_acceptance',code/'b13_frontend_workflow.py',['accept','--library',name],cpu=24,needs=[need(BASE/'workflow/score_packs'/name/'COMPLETE.json','COMPLETE_B13_FRONT_END_FRESH_SCORER_PACK')],priority=40))
 atomic(ROOT/'resources/submissions/r065_frontend.json',dict(time=stamp(),tasks=tasks,scope='User five logical front-end E2E tasks, 11 independent libraries and15 first-wave fresh models. All formal tasks wait currentIL/v2 full completion. Random seeds retained; critical training repeats decided after results.',library_manifest=ref(BASE/'LIBRARIES.json')),True);print('FRONT_END_TASK_GRAPH_SUBMITTED',len(tasks),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['fit_pack','prepare_workflow','auxiliary_gate','score_pack','accept','dispatch']);p.add_argument('--library');a=p.parse_args();{'fit_pack':lambda:fit_pack(a),'prepare_workflow':lambda:prepare_workflow(a),'auxiliary_gate':lambda:auxiliary_gate(a),'score_pack':lambda:score_pack(a),'accept':lambda:accept(a),'dispatch':dispatch}[a.action]()
