"""Clean v1 original-G initialization; ordinary cached conditions and fixed teacher only."""
from b13_common import *
from collections import OrderedDict
import numpy as np,torch
R11=W/'1101-repair_selection_integration_batch11';B10=W/'1031-latent_selection_bottleneck_batch10';B8=W/'1028-drivor_trajectory_selection_batch8';S8=B8/'stage2'
class Data:
 def __new__(cls,cfg=None):
  if cfg and cfg.get('base_family') in ['IL_V2','IL_V1','CONTINUED_RL','FRONT_CONTROL','MIXED_RL']:
   from b13_il_core import Data as ILData
   return ILData(cfg)
  return super().__new__(cls)
 def __init__(self,cfg=None):
  self.cfg=cfg or {};self.candidates=9;self.dose=np.float32(self.cfg.get('lambda_fixed',1.))
  from b10_common import read as legacy_read
  self.meta=read(S8/'manifests/DATA.json');proof=read(B10/'shared_assets/driver_z/COMPLETE.json');self.mapping=np.load(proof['mapping'],mmap_mode='r');self.paths=proof['shards'];self.opened=OrderedDict()
  self.delta=np.load(W/'1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy',mmap_mode='r');self.probe=np.load(B10/'shared_assets/probe_noise/formal/draws.npy',mmap_mode='r');self.plans=np.load(self.cfg.get('trajectory_path',str(B8/'cache/candidates/D_C8_original/TRAJECTORIES.npy')),mmap_mode='r')
  teacher=read(self.cfg.get('behavior_teacher',str(R11/'stage4/teacher32/COMPLETE.json')));payload=teacher['result'] if 'result' in teacher else teacher['teacher_final'];z=np.load(payload['path']);self.ids=z['indices'].copy();self.states=z['states'].copy() if 'states' in z.files else None;self.final_states=self.states[:,:,2] if self.states is not None else z['final_states'].copy();self.where={int(i):j for j,i in enumerate(self.ids)};assert len(self.ids)==32768 and set(self.ids)<=set(self.meta['indices']['TRAIN']) and self.final_states.shape==(32768,9,8,3)
 def batch(self,ids):
  zs=[];masks=[];aux=[]
  for i in ids:
   shard,offset=self.mapping[int(i)];shard=int(shard)
   if shard not in self.opened:
    path=Path(self.paths[shard]);self.opened[shard]={k:np.load(path/(k+'.npy'),mmap_mode='r') for k in ['z','mask','aux']}
    if len(self.opened)>24:self.opened.popitem(last=False)
   row=self.opened[shard];zs.append(np.array(row['z'][offset]));masks.append(np.array(row['mask'][offset]));aux.append(np.array(row['aux'][offset]))
  arrays=dict(z=np.stack(zs),mask=np.stack(masks),aux=np.stack(aux),delta=np.array(self.delta[list(ids)],dtype=np.float32)*self.dose,probe=np.array(self.probe[list(ids)],dtype=np.float32),plans=np.array(self.plans[list(ids),:,0],dtype=np.float32))
  if all(int(i) in self.where for i in ids):arrays['target']=np.array(self.final_states[[self.where[int(i)] for i in ids]],dtype=np.float32)
  return {k:torch.from_numpy(v) for k,v in arrays.items()}
def make_model(cfg):
 if cfg.get('auxiliary_kind')=='TOKEN_READOUT':
  from b13_light_aux_model import Model
  return Model(cfg)
 if cfg.get('base_family') in ['IL_V2','IL_V1','CONTINUED_RL','FRONT_CONTROL','MIXED_RL']:
  from b13_il_core import make_model as ILModel
  return ILModel(cfg)
 from b10_process_model import Model as Original
 from b11_three_span_model import Model as Three
 class Auxiliary(Original):
  def __init__(self):
   # Original constructor loads ONLY the declared native action-head extract;
   # no b8 bridge, historical two-step, front teacher, or learned scorer is loaded.
   super().__init__(dict(initialization='native',seed=cfg['seed']));self.calls=0;self.set_calls(3 if cfg['course']=='DIRECT3' else 2)
  def set_calls(self,calls):
   self.calls=calls;aa=self.head.ddim_alphas.detach().float();starts=aa[[0,2,4]] if calls==3 else aa[[0,2]];ends=torch.stack([aa[2],aa[4],aa.new_tensor(1.)]) if calls==3 else torch.stack([aa[2],aa.new_tensor(1.)]);self.span_A=torch.sqrt(ends/starts);self.span_B=torch.sqrt(1-ends)-self.span_A*torch.sqrt(1-starts);self.span_timesteps=[int(self.head.ddim_t[k]) for k in ([0,2,4] if calls==3 else [0,2])]
  def forward(self,e):return Three.forward(self,e,teacher_forced=False) if self.calls==3 else Original.forward(self,e,teacher_forced=False)
 return Auxiliary()
def audit_sources():
 environment('v1_source_audit');check_code();data=Data();source=read(B10/'shared_assets/driver_head/COMPLETE.json');cfg=read(B1/'configs/repair_final_baseline.json');assert source['source_checkpoint']['sha256']==cfg['checkpoint_sha256'];assert sha(source['weights']['path'])==source['weights']['sha256'];teacher=read(R11/'stage4/teacher32/COMPLETE.json');assert sha(teacher['result']['path'])==teacher['result']['sha256'];truth=np.load(B8/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');stats={}
 for label,ids in [('teacher32',data.ids),('TRAIN',data.meta['indices']['TRAIN'])]:
  base=truth[ids,0,:,0].mean(1)*100;stats[label]=dict(scenes=len(ids),Base_PDMS=float(base.mean()),failure_fraction=float((base<70).mean()),mid_fraction=float(((base>=70)&(base<=90)).mean()))
 atomic(ROOT/'stage0_sources/V1_CORE_SOURCE_AUDIT.json',dict(status='PASS_B13_V1_CORE_DECLARED_INPUTS',time=stamp(),native_head=ref(B10/'shared_assets/driver_head/COMPLETE.json'),checkpoint=dict(path=cfg['checkpoint'],sha256=cfg['checkpoint_sha256']),behavior_teacher=ref(R11/'stage4/teacher32/COMPLETE.json'),driver_conditions=ref(B10/'shared_assets/driver_z/COMPLETE.json'),original_expert_program=ref(W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/full_six_evaluation/preparation/v2/programs/D_C8_original.json'),source_statistics=stats,no_historical_learned_initialization=True,no_synthetic_examples=True,teacher32_train_only=True),True);print('B13_V1_SOURCE_AUDIT_PASS',stats,flush=True)
def replay_gate():
 environment('v1_native_replay');check_code()
 from b10_driver_teacher import sample_chain
 data=Data();model=make_model(dict(course='DIRECT3',seed=20261026)).cuda().eval();cases=read(S8/'manifests/CASES.json')['cases'];rows=[]
 for i in data.ids[:3]:
  e={k:v.cuda() for k,v in data.batch([int(i)]).items()}
  for k in [0,1,8]:
   with torch.no_grad():states,plan=sample_chain(model.head,e['z']+e['mask'].float()[...,None]*e['delta'][:,k,None],e['aux'],cases[int(i)]['token'])
   err=float((plan-e['plans'][0,k]).abs().max());state_err=float((states[2]-e['target'][0,k]).abs().max());assert err<2e-4 and state_err<1e-6,(i,k,err,state_err);rows.append(dict(index=int(i),candidate=k,trajectory_error=err,teacher_state_error=state_err))
 atomic(ROOT/'stage0_sources/V1_REPLAY_GATE.json',dict(status='PASS_B13_V1_ORIGINAL_G_EXPERT_TEACHER_REPLAY',time=stamp(),rows=rows,no_learned_bridge_loaded=True),True);print('B13_V1_REPLAY_PASS',rows,flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',nargs='?',default='audit',choices=['audit','replay']);a=p.parse_args();audit_sources() if a.action=='audit' else replay_gate()
