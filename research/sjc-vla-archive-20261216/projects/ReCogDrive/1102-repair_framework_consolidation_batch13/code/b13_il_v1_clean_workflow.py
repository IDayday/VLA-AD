"""Low-priority IL/PDMS transfer of the declared clean three-step workflow."""
from b13_common import *
from b13_il_v1_clean_library import BASE,location,label
import argparse

def config_path(K,dose,seed):return ROOT/f'configs/IL_v1_clean/K{K}_{label(dose)}_S{seed}.json'
def model_name(K,dose,seed):return f'IL_V1_CLEAN_K{K}_{label(dose)}_S{seed}'
WF=BASE/'workflow'

def prepare(a):
 check_code();configs=[];s8=W/'1028-drivor_trajectory_selection_batch8/stage2'
 for dose in [1.,1.5,2.]:
  proof=location(a.K,dose)/'merged/COMPLETE.json';d=read(proof);assert d['K']==a.K and d['lambda_fixed']==dose and d['scenes']==115434 and d['teacher_count']==32768
  for seed in [20261026,20261027,20261028]:
   p=config_path(a.K,dose,seed);cfg=dict(name=model_name(a.K,dose,seed),base_family='IL_V1',workflow_root=str(WF),data_manifest=str(BASE/'DATA.json'),K=a.K,course='DIRECT3',seed=seed,epochs=4,global_batch=32,learning_rate=1e-5,reset_optimizer_at=[1,3],lambda_fixed=dose,view='current front only',no_CEM=True,no_synthetic=True,native_head_source=str(RUN/'behavior_teacher/COMPLETE.json'),driver_conditions=str(BASE/'input_cache/COMPLETE.json'),behavior_teacher=str(proof),teacher_count=32768,probe_path=str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy'),delta_path=d['delta_path'],trajectory_path=d['trajectory_path'],components_path=d['components_path'],scene_path=str(s8/'cache/native_scene_v1/scene.npy'),ego_path=str(s8/'cache/native_scene_v1/ego.npy'),source_experts=ref(location(a.K,dose)/'BANK_SELECTION.json'),template=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json'),criterion='complete real TUNE PDMS; TEST excluded from selection',source_GT_all_current_IL_and_actual_PDMS=True,no_historical_repair_weight=True)
   atomic(p,cfg,True);configs.append(str(p))
 atomic(WF/f'K{a.K}_CONFIGS.json',dict(status='READY_B13_IL_V1_FRESH_WORKFLOW_CONFIGS',time=stamp(),K=a.K,configs=configs,same_training_budget_as_IL_v2=True,original_IL_initialization=True,clean_pairing=True),True)

def smoke(a):
 cfg=read(config_path(a.K,1.5,20261026));environment(f'IL_v1_A_DSW_K{a.K}');check_code();import numpy as np,torch
 from b13_v1_core import Data,make_model
 from b10_driver_teacher import sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;data=Data(cfg);ids=[int(i) for i in data.ids[:2]];e={k:v.cuda() for k,v in data.batch(ids).items()};m=make_model(cfg).cuda();before=m.frozen_hash();o=m(e);loss=16*(o['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();gradient=torch.nn.utils.clip_grad_norm_([p for p in m.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True);assert gradient>0 and torch.isfinite(loss);checks=[];rows=read(BASE/'DATA.json')['rows']
 with torch.no_grad():
  for j,i in enumerate(ids):
   for k in [0,1,a.K]:
    states,plan=sample_chain(m.head,e['z'][j:j+1]+e['mask'][j:j+1].float()[...,None]*e['delta'][j:j+1,k,None],e['aux'][j:j+1],rows[i]['token'],noise=0);err=float((states[2]-e['target'][j,k]).abs().max());assert err<1e-6;checks.append(dict(index=i,candidate=k,teacher_state_error=err))
 assert m.frozen_hash()==before;atomic(WF/f'engineering/K{a.K}/DSW_GATE.json',dict(status='PASS_B13_IL_V1_FRESH_A_DSW',time=stamp(),K=a.K,loss=float(loss),gradient=float(gradient),checks=checks,original_IL_G_exact=True,not_GT_replay=True),True)

def gate(a):
 check_code();run=WF/'runs'/model_name(a.K,1.5,20261026)/'real16';assert read(run/'COMPLETE.json')['engineering_only'];checks=[]
 for epoch in range(1,5):
  p=run/f'epoch{epoch}';d=read(p/'COMPLETE.json');rank=[read(p/f'rank{r:02d}_FINAL.json') for r in range(16)];exposure=[read(p/f'rank{r:02d}_EXPOSURE.json') for r in range(16)];assert d['engineering_only'] and d['calls']==3 and len({r['weights_sha256'] for r in rank})==1 and len({i for r in exposure for i in r['indices']})==32 and any(t['gradient']>0 for t in d['trace']);checks.append(dict(epoch=epoch,ranks=16,calls=3,distinct_first_batch=32))
 atomic(WF/f'engineering/K{a.K}/REAL16_GATE.json',dict(status='PASS_B13_IL_V1_FRESH_A_REAL16',time=stamp(),K=a.K,checks=checks,engineering_only=True),True)

def score_pack(a):
 check_code();paths=[str(config_path(a.K,d,20261026)) for d in [1.,1.5,2.]] if a.action=='score_pack' else read(WF/'REPEAT_CONFIGS.json')['configs'];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=len(paths);out=WF/'score_packs'/('first_K'+str(a.K) if a.action=='score_pack' else 'repeats');out.mkdir(parents=True,exist_ok=True);children=[]
 for j,path in enumerate(paths):
  cfg=read(path);assert read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434;log=(out/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',path],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
 errors=[]
 for child,log,name in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(name=name,returncode=rc))
 assert not errors,errors;atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_V1_FRESH_FH_PACK',time=stamp(),models=[r[2] for r in children],one_training_process_per_GPU=True),True)

def check_model(cfg):
 import numpy as np
 run=WF/'scorers'/cfg['name']/'formal';done=read(run/'COMPLETE.json');assert done['status']=='COMPLETE_B13_V1_CORE_SCORER' and not done['engineering_only'];curves=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];best=max(curves,key=lambda r:(r['PDMS'],-r['epoch']));epoch=best['epoch'];assert epoch==done['main_epoch']==read(run/'SELECTION.json')['epoch'];initial=read(run/'INITIALIZATION.json');assert initial['no_historical_learned_init'] and initial['base_family']=='IL_V1' and initial['views']=='current front only';prediction=read(WF/'predictions'/cfg['name']/'formal/COMPLETE.json');assert prediction['scenes']==115434 and not prediction['engineering_only'];assert sha(prediction['model']['path'])==prediction['model']['sha256']
 for e in range(1,5):
  folder=WF/'runs'/cfg['name']/f'formal/epoch{e}';d=read(folder/'COMPLETE.json');ranks=[read(folder/f'rank{r:02d}_FINAL.json') for r in range(16)];assert d['exposed']==32768 and d['calls']==(0 if cfg.get('auxiliary_kind')=='TOKEN_READOUT' else 3) and not d['engineering_only'] and len({r['weights_sha256'] for r in ranks})==1 and any(t['gradient']>0 for t in d['trace']);s=read(run/f'epoch{e}/COMPLETE.json');assert s['exposed']==85813 and any(t['gradient']>0 for t in s['trace'])
 feedback=read(cfg['behavior_teacher']);raw=np.load(feedback['components_path'],mmap_mode='r');meta=read(BASE/'DATA.json');baseline=read(BASE/'base/COMPLETE.json');base_raw=np.load(baseline['components_path'],mmap_mode='r');rows=[]
 for ep in sorted({epoch,4}):
  for pop in ['TRAIN','TUNE','TEST']:
   if pop=='TRAIN' and ep!=epoch:continue
   receipt=run/f'epoch{ep}/evaluation/{pop}/COMPLETE.json';d=read(receipt);z=np.load(d['result']['path']);ids=np.array(meta['indices'][pop]);assert np.array_equal(ids,z['indices']);assert z['scores'].shape==(len(ids),cfg['K']+1) and np.isfinite(z['scores']).all();choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice']);actual=np.asarray(raw[ids,choice,:,0])*100;base=np.asarray(raw[ids,0,:,0])*100;assert np.max(abs(base-np.asarray(base_raw[ids,:,0])*100))<1e-8 and np.max(abs(actual-z['selected_per_noise']))<1e-10 and abs(float(actual.mean())-d['PDMS'])<1e-10;oracle=np.asarray(raw[ids,...,0]).mean(2).max(1)*100;rows.append(dict(population=pop,epoch=ep,main=ep==epoch,PDMS=float(actual.mean()),Base_PDMS=float(base.mean()),delta=float((actual-base).mean()),Oracle_PDMS=float(oracle.mean()),source=ref(receipt)))
 return dict(name=cfg['name'],K=cfg['K'],dose=cfg['lambda_fixed'],seed=cfg['seed'],epoch=epoch,TUNE_PDMS=best['PDMS'],rows=rows,config=ref(config_path(cfg['K'],cfg['lambda_fixed'],cfg['seed'])))

def first():
 check_code();models=[check_model(read(config_path(k,d,20261026))) for k in [7,8,9,10] for d in [1.,1.5,2.]];ordered=sorted(models,key=lambda m:(-m['TUNE_PDMS'],m['K'],m['dose']));short=ordered[:2]
 if ordered[0]['TUNE_PDMS']-ordered[2]['TUNE_PDMS']<=.05:short.append(ordered[2])
 atomic(WF/'FIRST_SEED_ACCEPTANCE.json',dict(status='PASS_B13_IL_V1_ALL12_FIRST_SEED_FULL_EVALUATION',time=stamp(),models=models,all_full_TRAIN_TUNE_TEST=True,all_GT_qualification_actual_PDMS=True),True);atomic(WF/'SHORTLIST.json',dict(status='FROZEN_B13_IL_V1_REPEAT_SHORTLIST_BY_TUNE',time=stamp(),models=[dict(K=m['K'],dose=m['dose'],TUNE_PDMS=m['TUNE_PDMS']) for m in short],uses_TEST=False,rule='top2 completeTUNE plus third within0.05 ofbest; same ILv2 rule'),True)

def repeats():
 check_code();code=Path(__file__).parent;paths=[str(config_path(m['K'],m['dose'],s)) for m in read(WF/'SHORTLIST.json')['models'] for s in [20261027,20261028]];atomic(WF/'REPEAT_CONFIGS.json',dict(status='READY_B13_IL_V1_TUNE_SHORTLIST_REPEATS',time=stamp(),configs=paths,uses_TEST=False),True);tasks=[];requirements=[]
 for path in paths:
  cfg=read(path);name=cfg['name'];tasks.append(submit('b13_r081_clean_'+name+'_A',code/'b13_v1_launch.py',['launch','--config',path],gpu=16,cpu=80,needs=[need(WF/f'engineering/K{cfg["K"]}/REAL16_GATE.json','PASS_B13_IL_V1_FRESH_A_REAL16')],priority=103));tasks.append(submit('b13_r081_clean_'+name+'_prediction',code/'b13_v1_prediction.py',['pool','--config',path],gpu=16,cpu=80,needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=104));requirements.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
 tasks.append(submit('b13_r081_clean_IL_v1_repeat_FH',code/'b13_il_v1_clean_workflow.py',['repeat_score_pack'],gpu=len(paths),cpu=48,needs=requirements,priority=105));tasks.append(submit('b13_r081_clean_IL_v1_final_acceptance',code/'b13_il_v1_clean_workflow.py',['final'],cpu=32,needs=[need(WF/'score_packs/repeats/COMPLETE.json','COMPLETE_B13_IL_V1_FRESH_FH_PACK')],priority=95));atomic(ROOT/'resources/submissions/r081_clean_IL_v1_repeats.json',dict(time=stamp(),tasks=tasks,uses_TEST=False),True)

def final():
 check_code();import numpy as np
 groups=[]
 for item in read(WF/'SHORTLIST.json')['models']:
  K=item['K'];dose=item['dose'];models=[check_model(read(config_path(K,dose,s))) for s in [20261026,20261027,20261028]];statistics={}
  for pop in ['TRAIN','TUNE','TEST']:
   rows=[next(r for r in m['rows'] if r['main'] and r['population']==pop) for m in models];values=np.array([r['PDMS'] for r in rows]);statistics[pop]=dict(mean=float(values.mean()),training_seed_SD=float(values.std(ddof=1)),values=values.tolist(),Base_PDMS=rows[0]['Base_PDMS'],delta=float(values.mean()-rows[0]['Base_PDMS']),Oracle_PDMS=rows[0]['Oracle_PDMS'])
  groups.append(dict(K=K,dose=dose,models=models,statistics=statistics))
 best=max(groups,key=lambda g:(g['statistics']['TUNE']['mean'],-g['K']));representative=max(best['models'],key=lambda m:m['TUNE_PDMS']);atomic(WF/'FINAL_ACCEPTANCE.json',dict(status='PASS_B13_IL_V1_FULL_REPEATED_TRANSFER',time=stamp(),groups=groups,source_clean_GT_pairing=ref(BASE/'expert_fitting/PAIRS.json'),all_pairs_exact_IL_PDMS=True),True);atomic(WF/'MAIN_SELECTION.json',dict(status='FROZEN_B13_IL_V1_MAIN_BY_REPEATED_TUNE',time=stamp(),K=best['K'],dose=best['dose'],representative=representative['config'],statistics=best['statistics'],uses_TEST=False),True)

def dispatch():
 check_code();code=Path(__file__).parent;tasks=[]
 for K in [7,8,9,10]:
  tasks.append(submit(f'b13_r081_clean_IL_v1_K{K}_prepare',code/'b13_il_v1_clean_workflow.py',['prepare','--K',K],cpu=16,needs=[need(location(K,d)/'merged/COMPLETE.json','COMPLETE_B13_EXPANDED_NEW_BASE_FULL_REPAIR_BEHAVIOR') for d in [1.,1.5,2.]],priority=95));cfg=config_path(K,1.5,20261026);tasks.append(submit(f'b13_r081_clean_IL_v1_K{K}_A_DSW',code/'b13_il_v1_clean_workflow.py',['smoke','--K',K],gpu=1,cpu=8,needs=[need(WF/f'K{K}_CONFIGS.json','READY_B13_IL_V1_FRESH_WORKFLOW_CONFIGS')],priority=96));tasks.append(submit(f'b13_r081_clean_IL_v1_K{K}_A_real16',code/'b13_v1_launch.py',['launch','--config',cfg,'--scope','real16','--steps',2],gpu=16,cpu=80,needs=[need(WF/f'engineering/K{K}/DSW_GATE.json','PASS_B13_IL_V1_FRESH_A_DSW')],priority=98));tasks.append(submit(f'b13_r081_clean_IL_v1_K{K}_A_gate',code/'b13_il_v1_clean_workflow.py',['gate','--K',K],cpu=12,needs=[need(WF/'runs'/model_name(K,1.5,20261026)/'real16/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=95));requirements=[]
  for dose in [1.,1.5,2.]:
   cfg=config_path(K,dose,20261026);name=model_name(K,dose,20261026);tasks.append(submit('b13_r081_clean_'+name+'_A',code/'b13_v1_launch.py',['launch','--config',cfg],gpu=16,cpu=80,needs=[need(WF/f'engineering/K{K}/REAL16_GATE.json','PASS_B13_IL_V1_FRESH_A_REAL16')],priority=101));tasks.append(submit('b13_r081_clean_'+name+'_prediction',code/'b13_v1_prediction.py',['pool','--config',cfg],gpu=16,cpu=80,needs=[need(WF/'runs'/name/'formal/COMPLETE.json','COMPLETE_B13_CORE_COURSE')],priority=102));requirements.append(need(WF/'predictions'/name/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS'))
  tasks.append(submit(f'b13_r081_clean_IL_v1_K{K}_FH',code/'b13_il_v1_clean_workflow.py',['score_pack','--K',K],gpu=3,cpu=24,needs=requirements,priority=103))
 tasks.append(submit('b13_r081_clean_IL_v1_all12_acceptance',code/'b13_il_v1_clean_workflow.py',['first'],cpu=32,needs=[need(WF/f'score_packs/first_K{k}/COMPLETE.json','COMPLETE_B13_IL_V1_FRESH_FH_PACK') for k in [7,8,9,10]],priority=95));tasks.append(submit('b13_r081_clean_IL_v1_repeat_dispatch',code/'b13_il_v1_clean_workflow.py',['repeats'],cpu=8,needs=[need(WF/'SHORTLIST.json','FROZEN_B13_IL_V1_REPEAT_SHORTLIST_BY_TUNE')],priority=96));atomic(ROOT/'resources/submissions/r081_clean_IL_v1_workflow.json',dict(time=stamp(),tasks=tasks,scope='Complete same clean workflow and K7..10 three-dose curriculum as ILv2; opportunistic lowpriority, strict current IL/PDMS qualified pairs only.'),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','gate','score_pack','repeat_score_pack','first','repeats','final','dispatch']);p.add_argument('--K',type=int,choices=[7,8,9,10],default=8);a=p.parse_args();{'prepare':lambda:prepare(a),'smoke':lambda:smoke(a),'gate':lambda:gate(a),'score_pack':lambda:score_pack(a),'repeat_score_pack':lambda:score_pack(a),'first':first,'repeats':repeats,'final':final,'dispatch':dispatch}[a.action]()
