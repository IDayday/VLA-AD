"""Use the original DiffGRPO method, native trainable projector and fixed initial actor."""
from b13_common import *
import copy,types,dataclasses
BASE=ROOT/'stage5_synthetic_rl/native_recipe'

def digest(module):
 from b13_syn_rl_core import digest as implementation
 return implementation(module)

def native_head():
 import torch
 from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner,GRPOConfig
 audit=read(BASE/'reference/METHOD_AUDIT.json');assert all(audit['method_AST_equality'].values());assert sha(audit['local']['path'])==audit['local']['sha256'];source=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json');saved=torch.load(source['weights']['path'],map_location='cpu',weights_only=False);cfg=copy.deepcopy(saved['config']);cfg.grpo=False;cfg.tune_projector=True;cfg.tune_diffusion_model=True;head=ReCogDriveDiffusionPlanner(cfg).cuda().float();head.load_state_dict(saved['state'],strict=True)
 for key,value in dataclasses.asdict(GRPOConfig()).items():
  if key not in ['metric_cache_path','reference_policy_checkpoint','scorer_config']:setattr(head,key,value)
 # Preserve constructor trainability; in particular native eta stays fixed.
 assert head.feature_encoder.weight.requires_grad and not any(p.requires_grad for p in head.eta.parameters())
 return head

def metric_path(row):
 if row['domain']=='SYNTHETIC':
  from b13_syn_rl_input import metric
  return metric(row)
 path=row['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
 return str(W/path[len(old):]) if path.startswith(old) else path

class Learner:
 def __init__(self,pool,reward_function=None):
  self.head=native_head();self.reference=copy.deepcopy(self.head).eval().requires_grad_(False);self.reference_hash=digest(self.reference);self.head.old_policy=self.reference;self.head.train();self.reference.eval();self.pool=pool;self.rows=None;self.last_metrics=None;self.eta_hash=digest(self.head.eta)
  def reward(head,trajectories,tokens,cache):
   import torch,numpy as np
   from b13_syn_rl_input import reward_group
   score_function=reward_function or reward_group;rows=self.rows;assert tokens==[r['identity'] for r in rows for _ in range(8)];assert set(cache)=={r['identity'] for r in rows};plans=trajectories.detach().float().cpu().numpy();jobs=[self.pool.submit(score_function,dict(row=row,trajectories=plans[j*8:(j+1)*8])) for j,row in enumerate(rows)];values=[[r['score'] for r in job.result(timeout=1800)] for job in jobs];array=np.asarray(values);assert array.shape==(len(rows),8) and np.isfinite(array).all();self.last_metrics=dict(reward=float(array.mean()),reward_std=float(array.std(1,ddof=1).mean()),constant_group_fraction=float((np.ptp(array,axis=1)<1e-8).mean()),raw_rewards=values)
   # Native reward_fn returns exactly the prediction dtype, including mixed precision.
   return torch.tensor(array.reshape(-1),device=trajectories.device,dtype=trajectories.dtype).detach()
  self.head.reward_fn=types.MethodType(reward,self.head)
 def loss(self,hidden,aux,rows):
  from transformers.feature_extraction_utils import BatchFeature
  self.rows=rows;self.head.metric_cache_loader=types.SimpleNamespace(metric_cache_paths={r['identity']:metric_path(r) for r in rows});result=self.head.forward_grpo(hidden,BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20])),[r['identity'] for r in rows]);self.last_metrics.update(policy_loss=float(result['policy_loss'].detach()),reference_BC=float(result['bc_loss'].detach()),group_size=8,native_forward_grpo_unmodified=True);return result['loss'],dict(self.last_metrics)
 def verify(self):assert digest(self.reference)==self.reference_hash and digest(self.head.eta)==self.eta_hash
 def actor_state(self):return {k:v.detach().cpu() for k,v in self.head.state_dict().items() if not k.startswith('old_policy.')}

def global_order(epoch,world=16,data=None,global_batch=None):
 import torch,numpy as np,math
 n=len(read(data or BASE/'DATA.json')['rows']);generator=torch.Generator().manual_seed(epoch);indices=torch.randperm(n,generator=generator).tolist();unit=global_batch or world;assert unit%world==0; padding=math.ceil(n/unit)*unit-n;indices+=indices[:padding];return np.asarray(indices,np.int64)

def load_batch(rows):
 import numpy as np,torch
 from b13_native_inputs import Inputs
 if not hasattr(load_batch,'reader'):load_batch.reader=Inputs()
 values=[load_batch.reader.one(row) for row in rows];length=max(v['hidden'].shape[0] for v in values);assert length<=2800;hidden=np.zeros((len(rows),length,1536),np.float32)
 for j,v in enumerate(values):hidden[j,:len(v['hidden'])]=v['hidden']
 return torch.from_numpy(hidden).pin_memory(),torch.tensor(np.stack([v['aux'] for v in values])).pin_memory()

def smoke():
 environment('native_RL_DSW');check_code();import torch,numpy as np,concurrent.futures,multiprocessing
 from b13_rl_long import score_init
 from model.utils.lr_scheduler import WarmupCosLR
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(0);rows=read(BASE/'DATA.json')['rows'];sample=[rows[0],next(r for r in rows if r['domain']=='SYNTHETIC')]
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer:
  model=Learner(scorer);h,aux=load_batch(sample);h=h.cuda();aux=aux.cuda();params=[p for p in model.head.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4,betas=(.9,.95));scheduler=WarmupCosLR(optimizer,min_lr=0.,lr=1e-4,warmup_epochs=0,epochs=10);assert optimizer.param_groups[0]['lr']==1e-4;before=model.head.feature_encoder.weight.detach().clone();scaler=torch.cuda.amp.GradScaler();optimizer.zero_grad(set_to_none=True)
  with torch.cuda.amp.autocast(dtype=torch.float16):loss,details=model.loss(h,aux,sample)
  assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer);gradient=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);projection_gradient=float(model.head.feature_encoder.weight.grad.norm());assert projection_gradient>0;scaler.step(optimizer);scaler.update();change=float((before-model.head.feature_encoder.weight).abs().max());assert change>0;model.verify();scheduler.step();assert abs(optimizer.param_groups[0]['lr']-(1+np.cos(np.pi/10))*0.5e-4)<1e-15
  atomic(BASE/'engineering/DSW_GATE.json',dict(status='PASS_B13_NATIVE_ORIGINAL_LOSS_PROJECTOR_AND_COSINE_DSW',time=stamp(),loss=float(loss),gradient=float(gradient),feature_encoder_gradient=projection_gradient,feature_encoder_maximum_update=change,reference_unchanged=True,native_eta_unchanged=True,original_method_AST_verified=True,mixed_real_synthetic_batch=True,precision='16-mixed',reward_details=details,source=ref(BASE/'reference/COMPLETE.json')),True);print('NATIVE_ORIGINAL_RL_DSW_PASS',float(loss),projection_gradient,change,flush=True)

if __name__=='__main__':smoke()
