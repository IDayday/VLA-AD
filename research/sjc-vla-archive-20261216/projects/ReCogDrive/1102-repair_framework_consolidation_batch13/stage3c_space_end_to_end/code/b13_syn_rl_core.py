"""Native DiffGRPO formula with a frozen projected prefix and explicit observed-4s reward."""
from b13_common import *
import types,dataclasses
def projected_forward(module,x):
 import torch
 return x if x.shape[-1]==384 else torch.nn.functional.linear(x,module.weight,module.bias)
def policy():
 from b10_driver_teacher import load_head
 from model.recogdrive_diffusion_planner import GRPOConfig
 head=load_head();cfg=GRPOConfig()
 for k,v in dataclasses.asdict(cfg).items():
  if k not in ['metric_cache_path','reference_policy_checkpoint','scorer_config']:setattr(head,k,v)
 head.feature_encoder.forward=types.MethodType(projected_forward,head.feature_encoder);head.requires_grad_(True);head.feature_encoder.requires_grad_(False);head.eta.requires_grad_(False);head.eval()
 return head
def digest(module):
 h=hashlib.sha256()
 for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
class Learner:
 def __init__(self,pool):
  import torch
  self.head=policy();self.reference=policy().requires_grad_(False);self.pool=pool;self.reference_hash=digest(self.reference);self.frozen_hash=digest(self.head.feature_encoder)
 def loss(self,z,aux,rows):
  import torch,numpy as np
  from b13_syn_rl_input import reward_group
  B=len(rows);G=8;zr=z.repeat_interleave(G,0);history=aux[:,:12];ego=aux[:,12:20]
  # Native sample_chain returns detached states, preserving the original estimator.
  with torch.no_grad():chains,trajs=self.head.sample_chain(zr,history.repeat_interleave(G,0),ego.repeat_interleave(G,0),deterministic=False)
  futures=[self.pool.submit(reward_group,dict(row=row,trajectories=trajs[i*G:(i+1)*G].cpu().numpy())) for i,row in enumerate(rows)];scored=[f.result(timeout=1200) for f in futures];reward=torch.tensor([[v['score'] for v in group] for group in scored],device='cuda',dtype=torch.float32);advantage=((reward-reward.mean(1,keepdim=True))/(reward.std(1,keepdim=True)+1e-8)).flatten().detach();advantage=advantage.clamp(torch.quantile(advantage,self.head.clip_advantage_lower_quantile),torch.quantile(advantage,self.head.clip_advantage_upper_quantile));K=chains.shape[1]-1;discount=self.head.gamma_denoising**(K-torch.arange(K,device='cuda')-1);weighted=(advantage.view(B,G,1)*discount.view(1,1,K)).reshape(-1)
  logp=self.head.get_logprobs(zr,history.repeat_interleave(G,0),ego.repeat_interleave(G,0),chains,deterministic=False).clamp(-5,2).mean((1,2));policy_loss=-(logp*weighted).mean()
  with torch.no_grad():reference_chain,_=self.reference.sample_chain(z,history,ego,deterministic=False)
  bc_loss=-self.head.get_logprobs(z,history,ego,reference_chain,deterministic=False).clamp(-5,2).view(B,K,8,3).mean((1,2,3)).mean();total=policy_loss+.1*bc_loss
  details=dict(reward=float(reward.mean()),reward_std=float(reward.std(1).mean()),constant_group_fraction=float((reward.max(1).values-reward.min(1).values<1e-8).float().mean()),policy_loss=float(policy_loss.detach()),reference_BC=float(bc_loss.detach()),group_size=G,noise_steps=K,raw_rewards=reward.detach().cpu().numpy().tolist())
  return total,details
 def verify(self):assert digest(self.reference)==self.reference_hash and digest(self.head.feature_encoder)==self.frozen_hash
