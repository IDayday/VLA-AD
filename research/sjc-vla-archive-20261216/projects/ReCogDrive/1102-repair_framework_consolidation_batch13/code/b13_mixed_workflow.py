"""Fresh auxiliary and single-front selection on the expanded new-Base dataset."""
from b13_common import *
from b13_mixed_base import BASE
import argparse

def scenes():
 check_code();import numpy as np
 from b13_mixed_visual import folder
 meta=read(BASE/'DATA.json');size=len(meta['rows']);out=BASE/'scene_cache';out.mkdir(parents=True,exist_ok=False);scene=np.lib.format.open_memmap(out/'scene.npy',mode='w+',dtype=np.float32,shape=(size,16,256));ego=np.lib.format.open_memmap(out/'ego.npy',mode='w+',dtype=np.float32,shape=(size,1,256));s8=W/'1028-drivor_trajectory_selection_batch8/stage2';scene[:115434]=np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r')[:,:16];ego[:115434]=np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r')
 for i in meta['indices']['SYN_TRAIN']:
  row=meta['rows'][i];receipt=read(folder(row)/'COMPLETE.json');assert receipt['sample_id']==row['sample_id'] and receipt['view']=='current front only';z=np.load(receipt['artifact']['path']);scene[i]=z['scene'];ego[i]=z['ego']
 scene.flush();ego.flush();atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_CURRENT_FRONT_SCENES',time=stamp(),scenes=size,scene_path=str(out/'scene.npy'),ego_path=str(out/'ego.npy'),only_actual_seen_synthetic_used=True,source=ref(BASE/'DATA.json'),native_DrivoR_visual_frozen=True),True)

def prepare():
 check_code();d=read(BASE/'library/merged/COMPLETE.json');meta=read(BASE/'DATA.json');visual=read(BASE/'scene_cache/COMPLETE.json');behavior=read(BASE/'base/behavior/COMPLETE.json');assert d['scenes']==visual['scenes']==len(meta['rows']);configs=[]
 for seed in [20261026,20261027,20261028]:
  p=ROOT/f'configs/mixed_continued_RL/S{seed}.json';cfg=dict(name=f'MIXED_NEWBASE_DIRECT3_S{seed}',base_family='MIXED_RL',workflow_root=str(BASE/'workflow'),data_manifest=str(BASE/'DATA.json'),K=8,course='DIRECT3',seed=seed,epochs=4,global_batch=32,learning_rate=1e-5,reset_optimizer_at=[1,3],lambda_fixed=1.5,view='current front only',no_CEM=True,native_head_source=str(BASE/'base/COMPLETE.json'),driver_conditions=str(BASE/'input_cache/COMPLETE.json'),behavior_teacher=str(BASE/'library/merged/COMPLETE.json'),teacher_count=d['teacher_count'],auxiliary_training_population='TRAIN_ALL',score_training_population='TRAIN_ALL',probe_path=behavior['probe_path'],delta_path=d['delta_path'],trajectory_path=d['trajectory_path'],components_path=d['components_path'],scene_path=visual['scene_path'],ego_path=visual['ego_path'],source_Base=ref(BASE/'base/COMPLETE.json'),source_experts=ref(BASE/'library/BANK_SELECTION.json'),template=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json'),real_and_synthetic_equal_scene_weights=True,synthetic_score='observed4s5_5_2_proxy; real labels official',initialization='selected continued RL original G plus zero noise adapter; native official DrivoR FH',no_historical_repair_weight=True);atomic(p,cfg,True);configs.append(str(p))
 atomic(BASE/'workflow/CONFIGS.json',dict(status='READY_B13_MIXED_NEW_BASE_FRESH_WORKFLOW',time=stamp(),configs=configs,teacher_count=d['teacher_count'],expanded_FH_training=len(meta['indices']['TRAIN_ALL']),only_current_front=True,source=ref(BASE/'library/merged/COMPLETE.json')),True)

def smoke():
 cfg=read(ROOT/'configs/mixed_continued_RL/S20261026.json');environment('mixed_newBase_A_DSW');check_code();import torch,numpy as np
 from b13_v1_core import Data,make_model
 from b10_driver_teacher import sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;data=Data(cfg);cases=read(BASE/'library/CASES.json')['cases'];ids=[int(data.ids[0]),next(int(i) for i in data.ids if cases[int(i)]['domain']=='SYNTHETIC')];e={k:v.cuda() for k,v in data.batch(ids).items()};model=make_model(cfg).cuda();before=model.frozen_hash();out=model(e);loss=16*(out['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();gradient=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True);assert gradient>0 and torch.isfinite(loss);checks=[]
 with torch.no_grad():
  for j,i in enumerate(ids):
   for k in [0,1,8]:
    state,_=sample_chain(model.head,e['z'][j:j+1]+e['mask'][j:j+1].float()[...,None]*e['delta'][j:j+1,k,None],e['aux'][j:j+1],cases[i]['token'],noise=0);error=float((state[2]-e['target'][j,k]).abs().max());assert error<1e-6;checks.append(dict(index=i,domain=cases[i]['domain'],candidate=k,original_G_teacher_error=error))
 assert model.frozen_hash()==before;atomic(BASE/'workflow/DSW_GATE.json',dict(status='PASS_B13_MIXED_NEW_BASE_AUXILIARY_DSW',time=stamp(),loss=float(loss),gradient=float(gradient),checks=checks,source_G=ref(BASE/'base/COMPLETE.json'),both_domains=True,not_formal_result=True),True)

def gate():
 check_code();root=BASE/'workflow/runs/MIXED_NEWBASE_DIRECT3_S20261026/real16';run=read(root/'COMPLETE.json');assert run['engineering_only'];checks=[]
 for epoch in range(1,5):
  d=read(root/f'epoch{epoch}/COMPLETE.json');ranks=[read(root/f'epoch{epoch}/rank{r:02d}_FINAL.json') for r in range(16)];assert d['calls']==3 and len({r['weights_sha256'] for r in ranks})==1 and any(r['gradient']>0 for r in d['trace']);checks.append(dict(epoch=epoch,calls=3,ranks_equal=True))
 atomic(BASE/'workflow/REAL16_GATE.json',dict(status='PASS_B13_MIXED_NEW_BASE_AUXILIARY_REAL16',time=stamp(),checks=checks,engineering_only=True),True)

def score_pack():
 check_code();configs=read(BASE/'workflow/CONFIGS.json')['configs'];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=3;out=BASE/'workflow/score_pack';out.mkdir(parents=True,exist_ok=True);children=[]
 for j,path in enumerate(configs):
  cfg=read(path);assert read(BASE/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==len(read(BASE/'DATA.json')['rows']);log=(out/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',path],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
 errors=[]
 for child,log,name in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(name=name,returncode=rc))
 assert not errors,errors;atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_NEW_BASE_THREE_SCORERS',time=stamp(),models=[r[2] for r in children],one_training_per_GPU=True,full_expanded_training=True),True)

def accept():
 check_code();import numpy as np
 meta=read(BASE/'DATA.json');bank=read(BASE/'library/merged/COMPLETE.json');truth=np.load(bank['components_path'],mmap_mode='r');rows=[]
 for path in read(BASE/'workflow/CONFIGS.json')['configs']:
  cfg=read(path);root=BASE/'workflow/scorers'/cfg['name']/'formal';d=read(root/'COMPLETE.json');assert not d['engineering_only'];epoch=d['main_epoch'];curves=[read(root/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];assert max(curves,key=lambda r:(r['PDMS'],-r['epoch']))['epoch']==epoch;populations={}
  for pop in ['TRAIN','TUNE','TEST','SYN_TRAIN']:
   receipt=root/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';v=read(receipt);z=np.load(v['result']['path']);ids=z['indices'];assert np.array_equal(ids,np.array(meta['indices'][pop]));choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice']);actual=np.asarray(truth[ids,choice,:,0])*100;baseline=np.asarray(truth[ids,0,:,0])*100;assert np.max(abs(actual-z['selected_per_noise']))<1e-10 and abs(actual.mean()-v['PDMS'])<1e-10;populations[pop]=dict(PDMS=float(actual.mean()),continued_Base_PDMS=float(baseline.mean()),repair_gain=float((actual-baseline).mean()),scenes=len(ids),metric=v['metric'],source=ref(receipt))
  rows.append(dict(name=cfg['name'],seed=cfg['seed'],selected_epoch=epoch,results=populations,config=ref(path),uses_TEST=False))
 statistics={}
 for pop in ['TRAIN','TUNE','TEST','SYN_TRAIN']:
  scores=np.array([r['results'][pop]['PDMS'] for r in rows]);base=rows[0]['results'][pop]['continued_Base_PDMS'];statistics[pop]=dict(mean=float(scores.mean()),training_seed_SD=float(scores.std(ddof=1)),continued_Base_PDMS=base,repair_gain=float(scores.mean()-base),scenes=rows[0]['results'][pop]['scenes'],metric=rows[0]['results'][pop]['metric'])
 representative=max(rows,key=lambda r:r['results']['TUNE']['PDMS']);atomic(BASE/'workflow/ACCEPTANCE.json',dict(status='PASS_B13_EXPANDED_SYNTHETIC_RL_AND_REPAIR_WORKFLOW',time=stamp(),models=rows,statistics=statistics,representative=representative['config'],representative_selected_by='complete realTUNE only',full_real_TRAIN_TUNE_TEST_and_SYN_separate=True,repair_pipeline_uses_actual_seen_SYN_in_all_stages=True,synthetic_proxy_not_called_official_PDMS=True,no_CEM=True,only_current_front=True,Base=ref(BASE/'base/COMPLETE.json'),library=ref(BASE/'library/BANK_SELECTION.json'),not_a_pure_synthetic_causal_effect_comparison=True),True);print('EXPANDED_REPAIR_FULL_ACCEPTANCE',statistics['TEST'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['scenes','prepare','smoke','gate','score_pack','accept']);a=p.parse_args();{'scenes':scenes,'prepare':prepare,'smoke':smoke,'gate':gate,'score_pack':score_pack,'accept':accept}[a.action]()
