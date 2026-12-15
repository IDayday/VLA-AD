"""Raw input, adapted reward and one real GRPO update on a single card."""
from b13_common import *
import concurrent.futures,multiprocessing
def score_init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('syn_rl_score/'+str(os.getpid()))
def main():
 environment('syn_rl_DSW');check_code();import torch,numpy as np
 from b13_syn_rl_input import RawEncoder,reward_group,BASE,case_folder
 from b13_syn_rl_core import Learner,digest
 torch.set_num_threads(1);rows=read(BASE/'resources/source_v2/DATA32.json')['TRAIN'][:2];encoder=RawEncoder();arrays=[];proof=[]
 for row in rows:
  values,identity=encoder.encode(row,strict=True);folder=case_folder(row);artifact=npz(folder/'INPUT.npz',**values);atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_FRESH_RAW_INPUT',time=stamp(),sample_id=row['sample_id'],row=row,result=artifact,identity=identity,projector_frozen=True,old_hidden_cache_used=False),True);arrays.append(values);proof.append(identity)
 del encoder;torch.cuda.empty_cache()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as pool:
  learner=Learner(pool);params=[p for p in learner.head.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=1e-4,betas=(.9,.95));z=torch.tensor(np.stack([v['z'] for v in arrays]),device='cuda');aux=torch.tensor(np.stack([v['aux'] for v in arrays]),device='cuda');before=digest(learner.head);torch.manual_seed(20261113);loss,details=learner.loss(z,aux,rows);assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);assert grad>0;optimizer.step();learner.verify();assert digest(learner.head)!=before
 atomic(BASE/'engineering/DSW_GRPO_GATE.json',dict(status='PASS_B13_SYN_RAW_REWARD_SINGLE_CARD_GRPO',time=stamp(),raw_inputs=proof,loss=float(loss.detach()),gradient=float(grad),details=details,reference_frozen=True,projector_frozen=True,old_matched_hidden_not_assumed=True,training_reward='observed 4s / TTC3.1s; original GRPO EP10:TTC5:C2 weights; not benchmark PDMS',policy_formula_source=ref(B1/'code/upstream/model/recogdrive_diffusion_planner.py'),no_formal_Base_gain_claim=True),True);print('B13_SYN_RAW_SINGLE_CARD_UPDATE_PASS',details,flush=True)
if __name__=='__main__':main()
