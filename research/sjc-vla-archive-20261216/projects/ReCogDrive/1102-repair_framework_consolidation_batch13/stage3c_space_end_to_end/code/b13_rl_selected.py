"""Full real TRAIN/TEST and explicit native-G extract of validation-selected continued RL."""
from b13_common import *
import argparse,types
BASE=ROOT/'stage5_synthetic_rl';S6=ROOT/'stage6_repair_after_synthetic_rl'
def arguments(population):
 selected=read(BASE/'LONG_BASE_SELECTION.json');assert selected['status']=='FROZEN_B13_BEST_NON_E0_RL_BY_FULL_TUNE';best=selected['best_non_E0'];return types.SimpleNamespace(branch='formal' if best['name']=='PURE_SYN' and best['updates']==256 else 'long/'+best['name'],segment=best['updates']//256-1,population=population,scope='formal',rank=0,world=64)
def evaluate(a):
 from b13_syn_base_eval import pool,merge
 args=arguments(a.population);pool(args);merge(args)
def extract():
 environment('selected_RL_own_G');check_code();import torch,numpy as np
 from b13_syn_base_eval import evaluation
 from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
 chosen=read(BASE/'LONG_BASE_SELECTION.json');args=arguments('TRAIN');model=read(evaluation(args)/'MODEL.json');results={}
 for pop in ['TRAIN','TEST','TUNE']:
  p=evaluation(args)/f'formal/{pop}/COMPLETE.json';d=read(p);assert d['population']==pop and d['scenes']==dict(TRAIN=85813,TEST=12146,TUNE=17475)[pop] and not d['engineering_only'];results[pop]=dict(PDMS=d['PDMS'],delta=d['delta'],source=ref(p))
 native=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json');source=torch.load(native['weights']['path'],map_location='cpu',weights_only=False);trained=torch.load(model['actor']['path'],map_location='cpu',weights_only=False);head=ReCogDriveDiffusionPlanner(source['config']);head.load_state_dict(trained['head'],strict=True);target=S6/'base/NATIVE_HEAD.pt';target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();tmp=target.with_suffix('.tmp');torch.save(dict(config=source['config'],state=trained['head'],identity=model),tmp);os.link(tmp,target);tmp.unlink()
 for key in source['state']:
  if key.startswith(('feature_encoder.','eta.','ddim_','ddpm_')):assert torch.equal(source['state'][key],trained['head'][key]),key
 atomic(S6/'base/COMPLETE.json',dict(status='READY_B13_CONTINUED_RL_NEW_REPAIR_BASE',time=stamp(),selection=ref(BASE/'LONG_BASE_SELECTION.json'),model=chosen['best_non_E0']['model'],weights=ref(target),original_prefix_unchanged=True,results=results,old_pairs_and_experts_not_reused=True,repair_workflow_mandatory_even_if_RL_delta_negative=True),True)
 atomic(BASE/'SELECTED_BASE_ACCEPTANCE.json',dict(status='PASS_B13_FULL_SELECTED_CONTINUED_RL_BASE',time=stamp(),selection=ref(BASE/'LONG_BASE_SELECTION.json'),results=results,S6_source=ref(S6/'base/COMPLETE.json'),TEST_not_used_to_select_checkpoint=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['evaluate','extract']);p.add_argument('--population',choices=['TRAIN','TEST'],default='TEST');a=p.parse_args();evaluate(a) if a.action=='evaluate' else extract()
