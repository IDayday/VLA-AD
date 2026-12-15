"""Reapply the frozen v1 main recipe to an actual continued-RL Base and its new experts."""
from b13_common import *
import argparse
S6=ROOT/'stage6_repair_after_synthetic_rl'
def prepare():
 check_code();m=read(S6/'library/merged/COMPLETE.json');assert m['scenes']==115434;configs=[]
 for seed in [20261026,20261027,20261028]:
  cfg=dict(name=f'SYN_RL_DIRECT3_S{seed}',base_family='CONTINUED_RL',workflow_root=str(S6/'workflow'),K=8,course='DIRECT3',seed=seed,epochs=4,global_batch=32,learning_rate=1e-5,reset_optimizer_at=[1,3],lambda_fixed=1.5,view='current front',no_CEM=True,no_synthetic_in_repair_training=True,new_synthetic_exposure_only_in_Base_RL=True,initialization='selected validation-only continued RL G plus zero noise adapter; native official DrivoR FH',native_head_source=str(S6/'base/COMPLETE.json'),driver_conditions=str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json'),behavior_teacher=str(S6/'library/merged/COMPLETE.json'),delta_path=m['delta_path'],trajectory_path=m['trajectory_path'],components_path=m['components_path'],template=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json'),newBase=ref(S6/'base/COMPLETE.json'),independent_new_pairs_and_experts=True)
  p=ROOT/f'configs/continued_RL/S{seed}.json';atomic(p,cfg,True);configs.append(str(p))
 atomic(S6/'workflow/CONFIGS.json',dict(status='READY_B13_CONTINUED_RL_MAIN_WORKFLOW',time=stamp(),configs=configs,base=ref(S6/'base/COMPLETE.json'),new_experts=ref(S6/'library/BANK_SELECTION.json'),method_template_unchanged=True),True)
def smoke():
 cfg=read(ROOT/'configs/continued_RL/S20261026.json');environment('newBase_A3_DSW');check_code();import numpy as np,torch
 from b13_v1_core import Data,make_model
 from b10_driver_teacher import sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;data=Data(cfg);i=int(data.ids[0]);e={k:v.cuda() for k,v in data.batch([i]).items()};model=make_model(cfg).cuda();before=model.frozen_hash();optimizer=torch.optim.AdamW([p for p in model.bridge.parameters() if p.requires_grad],lr=1e-5);optimizer.zero_grad(set_to_none=True);out=model(e);loss=16*(out['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();grad=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True);assert float(grad)>0 and torch.isfinite(loss)
 with torch.no_grad():
  token=data.meta['rows'][i]['token'];target,_=sample_chain(model.head,e['z'],e['aux'],token,noise=0);error=float((target[2]-e['target'][0,0]).abs().max());assert error<1e-6
 optimizer.step();assert model.frozen_hash()==before;atomic(S6/'workflow/DSW_GATE.json',dict(status='PASS_B13_NEW_BASE_DIRECT3_DSW',time=stamp(),loss=float(loss),gradient=float(grad),maximum_initial_teacher_Base_state_error=error,frozen_hash_unchanged=True,source=ref(S6/'base/COMPLETE.json'),not_legacy_original_G_init=True),True)
def gate():
 check_code();run=S6/'workflow/runs/SYN_RL_DIRECT3_S20261026/real16';assert read(run/'COMPLETE.json')['engineering_only'];rows=[]
 for epoch in range(1,5):
  done=read(run/f'epoch{epoch}/COMPLETE.json');rank=[read(run/f'epoch{epoch}/rank{r:02d}_FINAL.json') for r in range(16)];assert len({r['weights_sha256'] for r in rank})==1;assert any(t['gradient']>0 for t in done['trace']);rows.append(dict(epoch=epoch,calls=done['calls'],rank_weights_identical=True))
 atomic(S6/'workflow/REAL16_GATE.json',dict(status='PASS_B13_NEW_BASE_AUXILIARY_REAL16',time=stamp(),rows=rows,own_G_initializer=True,old_learned_parent_used=False),True)
def score_pack():
 check_code();configs=read(S6/'workflow/CONFIGS.json')['configs'];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=3;folder=S6/'workflow/score_pack';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j,p in enumerate(configs):
  cfg=read(p);assert read(S6/'workflow/predictions'/cfg['name']/'formal/COMPLETE.json')['scenes']==115434;log=(folder/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',p],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
 errors=[]
 for child,log,name in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(name=name,returncode=rc))
 assert not errors,errors
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_CONTINUED_RL_MAIN_SCORERS',time=stamp(),models=[c[2] for c in children],one_training_per_GPU=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','gate','score_pack']);a=p.parse_args();{'prepare':prepare,'smoke':smoke,'gate':gate,'score_pack':score_pack}[a.action]()
