"""PDMS transfer uses IL's own cached interface/G and newly qualified same-model/same-metric GT fits."""
from b13_common import *
import argparse,pickle
BASE=ROOT/'stage4_il_v1_clean'

def label(dose):return {1.:'L1',1.5:'L15',2.:'L2'}[float(dose)]
def location(K,dose=None):return BASE/'library'/f'K{K}'/('screen' if dose is None else label(dose))

def prepare():
 check_code();import numpy as np
 meta=read(NV/'resources/DATA.json');baseline=read(BASE/'base/COMPLETE.json');values=np.load(baseline['components_path'],mmap_mode='r');fit=pickle.loads(Path(read(BASE/'expert_fitting/fold0/COMPLETE.json')['artifact']['path']).read_bytes());rows=[]
 for r in meta['rows']:
  c=dict(r,domain='REAL_REPLAY',identity='REAL|'+r['token']);c['fold']=int(fit['folds'].get(c['session'],int(hashlib.sha256(c['session'].encode()).hexdigest()[:8],16)%5));old='/mnt/sjc_workspace/ReCogDrive/'
  if c['metric_cache'].startswith(old):c['metric_cache']=str(W/c['metric_cache'][len(old):])
  rows.append(c)
 train=meta['indices']['TRAIN'];failed=[i for i in train if values[i,0,0]<.7];normal=sorted([i for i in train if values[i,0,0]>=.7],key=lambda i:hashlib.sha256(('b13-IL-normal|'+rows[i]['token']).encode()).hexdigest())[:8192];teacher_ref=read(W/'1101-repair_selection_integration_batch11/stage4/teacher32/COMPLETE.json');teacher=np.load(teacher_ref['result']['path'])['indices'].tolist();indices=dict(meta['indices'],TRAIN_ALL=list(train));atomic(BASE/'DATA.json',dict(status='READY_B13_IL_V1_METHOD_DATA',time=stamp(),rows=rows,indices=indices,teacher_indices=teacher,only_real_TRAIN=True,all_GT_pairs_from_current_IL_and_actual_PDMS=True),True);proof=read(RUN/'input_cache_post/v1/COMPLETE.json');atomic(BASE/'input_cache/COMPLETE.json',dict(proof,reuse_identity_source=ref(RUN/'input_cache_post/v1/COMPLETE.json'),no_new_projection=True),True);atomic(BASE/'base/behavior/COMPLETE.json',dict(status='REUSED_B13_IL_V1_TRUE_BASE_BEHAVIOR',time=stamp(),scenes=115434,trajectory_path=baseline['trajectory_path'],components_path=baseline['components_path'],probe_path=str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy'),source=ref(BASE/'base/COMPLETE.json'),no_new_Base_inference_or_scoring=True),True)
 common=BASE/'library/CASES.json';atomic(common,dict(status='READY_B13_IL_V1_LIBRARY_CASES',time=stamp(),cases=rows,OOF_indices=failed+normal,OOF_engineering=failed[:32]+normal[:32],full_engineering=failed[:32]+normal[:32],failures=len(failed),normal_reference=len(normal),failure_population_weight=len(failed)/len(train),teacher_indices=teacher,indices=indices,K_menu=[7,8,9,10],strength_menu=[1.,1.5,2.],source=ref(BASE/'DATA.json'),ordinary_input_only_for_execution=True),True)
 for K in [7,8,9,10]:
  for dose in [None,1.,1.5,2.]:
   root=location(K,dose);root.mkdir(parents=True,exist_ok=True);(root/'CASES.json').symlink_to(common)
 print('IL_V1_SHARED_BEHAVIOR_PREPARED',len(failed),len(teacher),flush=True)

def bind(a):
 import b13_mixed_library as implementation
 from b13_il_library import head
 screen=a.scope.endswith('OOF') or a.action=='select';implementation.BASE=BASE;implementation.LIB=location(a.K,None if screen else a.dose);implementation.FIT_ROOT=BASE/'expert_fitting';implementation.K=a.K;implementation.DOSE=1.5 if screen else a.dose;implementation.head=head;return implementation

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;root=bind(a).LIB;folder=root/a.scope/f'pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  rank=a.pool*64+j;log=(folder/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--K',str(a.K),'--dose',str(a.dose),'--scope',a.scope,'--rank',str(rank),'--world',str(a.world)];child=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL',time=stamp(),scope=a.scope,pool=a.pool,K=a.K,dose=a.dose,original_IL=True,official_PDMS=True),True)

def publish(a):
 check_code();source=location(a.K)/'BANK_SELECTION.json';selected=read(source);assert selected['K']==a.K and selected['uses_TUNE_or_TEST'] is False
 for dose in [1.,1.5,2.]:atomic(location(a.K,dose)/'BANK_SELECTION.json',dict(selected,screening_dose=1.5,execution_dose=dose,source_operator_selection=ref(source),same_selected_families_across_strengths=True),True)
 atomic(location(a.K)/'PUBLISHED.json',dict(status='FROZEN_B13_IL_V1_SHARED_OPERATOR_FAMILIES',time=stamp(),K=a.K,source=ref(source),strength_menu=[1.,1.5,2.]),True)

def dispatch():
 check_code();code=Path(__file__).resolve();tasks=[];prefix='b13_r080_clean_IL_v1';ready=need(BASE/'DATA.json','READY_B13_IL_V1_METHOD_DATA')
 for K in [7,8,9,10]:
  screen=location(K);tasks.append(submit(prefix+f'_K{K}_OOF_DSW',code,['worker','--K',K,'--scope','DSW_OOF','--world',1],gpu=1,cpu=8,needs=[ready],priority=97));tasks.append(submit(prefix+f'_K{K}_OOF_DSW_gate',code,['gate','--K',K,'--scope','DSW_OOF'],cpu=8,needs=[need(screen/'DSW_OOF/workers/000/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK')],priority=95));tasks.append(submit(prefix+f'_K{K}_OOF_real16',code,['pool','--K',K,'--scope','real16OOF','--world',64],gpu=16,cpu=112,needs=[need(screen/'DSW_OOF_GATE.json','PASS_B13_MIXED_LIBRARY_DSW')],priority=98));tasks.append(submit(prefix+f'_K{K}_OOF_real16_gate',code,['gate','--K',K,'--scope','real16OOF'],cpu=12,needs=[need(screen/'real16OOF/pools/00/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL')],priority=95))
  for q in range(4):tasks.append(submit(prefix+f'_K{K}_OOF{q}',code,['pool','--K',K,'--scope','OOF','--pool',q,'--world',256],gpu=16,cpu=112,needs=[need(screen/'real16OOF_GATE.json','PASS_B13_MIXED_LIBRARY_REAL16')],priority=99))
  tasks.append(submit(prefix+f'_K{K}_operator_select',code,['select','--K',K,'--world',256],cpu=24,needs=[need(screen/f'OOF/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL') for q in range(4)],priority=95));tasks.append(submit(prefix+f'_K{K}_publish_families',code,['publish','--K',K],cpu=8,needs=[need(screen/'BANK_SELECTION.json','FROZEN_B13_MIXED_NEW_BASE_OPERATOR_BANK')],priority=95))
  for dose in [1.,1.5,2.]:
   root=location(K,dose);key=f'K{K}_{label(dose)}';tasks.append(submit(prefix+'_'+key+'_DSW',code,['worker','--K',K,'--dose',dose,'--scope','DSW','--world',1],gpu=1,cpu=8,needs=[need(screen/'PUBLISHED.json','FROZEN_B13_IL_V1_SHARED_OPERATOR_FAMILIES')],priority=97));tasks.append(submit(prefix+'_'+key+'_DSW_gate',code,['gate','--K',K,'--dose',dose,'--scope','DSW'],cpu=8,needs=[need(root/'DSW/workers/000/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK')],priority=95));tasks.append(submit(prefix+'_'+key+'_real16',code,['pool','--K',K,'--dose',dose,'--scope','real16','--world',64],gpu=16,cpu=112,needs=[need(root/'DSW_GATE.json','PASS_B13_MIXED_LIBRARY_DSW')],priority=98));tasks.append(submit(prefix+'_'+key+'_real16_gate',code,['gate','--K',K,'--dose',dose,'--scope','real16'],cpu=12,needs=[need(root/'real16/pools/00/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL')],priority=95))
   for q in range(16):tasks.append(submit(prefix+'_'+key+f'_full{q}',code,['pool','--K',K,'--dose',dose,'--pool',q,'--world',1024],gpu=16,cpu=112,needs=[need(root/'real16_GATE.json','PASS_B13_MIXED_LIBRARY_REAL16')],priority=100))
   tasks.append(submit(prefix+'_'+key+'_merge',code,['merge','--K',K,'--dose',dose,'--world',1024],cpu=32,needs=[need(root/f'full/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL') for q in range(16)],priority=95))
 atomic(ROOT/'resources/submissions/r080_clean_IL_v1_library_dispatched.json',dict(time=stamp(),tasks=tasks,scope='Lowest-priority exact requested IL/v1 transfer K7..10 and three doses; cached ownIL input/G, clean same-IL/PDMS endpoints; no historical RL/v2 fit sources. New shared expert feedback is allowed and essential.',preserves_all_current_main_line_tasks=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','select','merge','publish','dispatch']);p.add_argument('--K',type=int,choices=[7,8,9,10],default=8);p.add_argument('--dose',type=float,choices=[1.,1.5,2.],default=1.5);p.add_argument('--scope',default='full');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--pool',type=int,default=0);a=p.parse_args()
 if a.action in ['worker','gate','select','merge']:getattr(bind(a),a.action)(a)
 else:{'prepare':prepare,'pool':lambda:pool(a),'publish':lambda:publish(a),'dispatch':dispatch}[a.action]()
