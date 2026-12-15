"""Frozen main recipe transplanted to IL/v2, explicit own-G targets and all K/dose configs."""
from b13_common import *
import argparse
def prepare(a):
 check_code();folder=RUN/f'full_feedback/v1/K{a.K}/merged/v1';configs=[]
 for l,(label,dose) in enumerate([('L1',1.),('L15',1.5),('L2',2.)]):
  proof=folder/f'L{l}/COMPLETE.json';data=read(proof);assert data['K']==a.K and data['dose']==dose and data['scenes']==115434
  for s in [20261026,20261027,20261028]:
   p=ROOT/f'configs/IL_v2/K{a.K}_{label}_S{s}.json';cfg=dict(name=f'IL_V2_K{a.K}_{label}_S{s}',base_family='IL_V2',workflow_root=str(RUN/'workflow'),K=a.K,course='DIRECT3',seed=s,epochs=4,global_batch=32,learning_rate=1e-5,reset_optimizer_at=[1,3],lambda_fixed=dose,view='current front',no_synthetic=True,no_CEM=True,initialization='declared own IL G and fresh zero noise adapter; native DrivoR F/H',behavior_teacher=str(proof),delta_path=data['arrays']['delta'],feedback=str(proof),source_workflow=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json'),criterion='full TUNE single-stage ePDMS including actual selected-policy EC; TEST not used for selection',six_heads_only=True)
   atomic(p,cfg,True);configs.append(str(p))
 atomic(RUN/f'workflow/K{a.K}_CONFIGS.json',dict(status='READY_B13_IL_MATCHED_MAIN_RECIPE',time=stamp(),K=a.K,configs=configs,first_seed=[p for p in configs if '20261026' in p],repeats_prepared_not_automatically_executed=True),True)
def smoke(a):
 environment('IL_auxiliary_DSW');check_code();import torch,numpy as np
 from b13_il_core import make_model
 from b13_il_library import Inputs,head
 from b13_il_feedback import BASE,root
 from b10_driver_teacher import sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(20261026);cfg=dict(base_family='IL_V2',seed=20261026,course='DIRECT3');model=make_model(cfg).cuda();native=head();state=native.state_dict();assert all(torch.equal(v.cpu(),model.head.state_dict()[k].cpu()) for k,v in state.items());manifest=read(BASE/'CASES.json');i=manifest['teacher32'][0];case=manifest['cases'][i];inputs=Inputs().one(i);proof=read(root(a.K,'DSW')/'cases'/case['token']/'COMPLETE.json');out=np.load(proof['arrays']['path']);probe=np.array(np.load(W/'1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy',mmap_mode='r')[i]);e={k:torch.tensor(v,device='cuda')[None] for k,v in dict(z=inputs['z'],mask=inputs['mask'],aux=inputs['aux'],delta=out['delta'][1],target=out['teacher_final'][1],probe=probe).items()};optimizer=torch.optim.AdamW([p for p in model.bridge.parameters() if p.requires_grad],lr=1e-5);before=model.frozen_hash();optimizer.zero_grad(set_to_none=True);prediction=model(e);loss=16*(prediction['endpoints'][:,:,-1]-e['target']).square().mean();loss.backward();grad=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True);assert float(grad)>0 and torch.isfinite(loss);optimizer.step();assert model.frozen_hash()==before
 with torch.no_grad():
  _,plan=sample_chain(native,e['z'],e['aux'],case['token'],noise=0);error=float(np.max(abs(plan.cpu().numpy()-out['trajectories'][1,0,0])));assert error<2e-4
 atomic(RUN/'workflow/DSW_GATE.json',dict(status='PASS_B13_IL_AUXILIARY_DSW',time=stamp(),K=a.K,loss=float(loss),gradient=float(grad),frozen_hash_unchanged=True,initial_head_all_parameters_exact_IL=True,original_G_replay_error=error,RL_head_loaded=False,architecture='same DIRECT3 main recipe; IL G initialization'),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke']);p.add_argument('--K',type=int,default=10);a=p.parse_args();{'prepare':lambda:prepare(a),'smoke':lambda:smoke(a)}[a.action]()
