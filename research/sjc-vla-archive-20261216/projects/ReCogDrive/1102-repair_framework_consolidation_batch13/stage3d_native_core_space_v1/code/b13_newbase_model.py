"""Differentiable action chain of the selected synthetic-RL Base; original prefix frozen."""
from b13_common import *
S6=ROOT/'stage6_repair_after_synthetic_rl'
class Model:
 def __init__(self):
  import torch
  from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
  from b13_il_library import Inputs
  self.source=read(S6/'base/COMPLETE.json');self.identity=self.source['weights'];saved=torch.load(self.identity['path'],map_location='cpu',weights_only=False);self.head=ReCogDriveDiffusionPlanner(saved['config']);self.head.load_state_dict(saved['state'],strict=True);self.head=self.head.cuda().float().eval().requires_grad_(False);self.inputs=Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');self.versions={k:p._version for k,p in self.head.named_parameters()};self.cfg=read(self.source['model']['path'])['config']
 def prepare(self,case):
  import torch,numpy as np,gzip,pickle
  c=dict(case);old='/mnt/sjc_workspace/ReCogDrive/'
  if c['feature_dir'].startswith(old):c['feature_dir']=str(W/c['feature_dir'][len(old):])
  identity=read(Path(c['feature_dir'])/'complete.json');assert identity['token']==c['token'] and identity['vlm_sha256']==self.cfg['vlm_sha256'] and identity['protocol_sha256']==self.cfg['cache_protocol_sha256'];targetfile=Path(c['feature_dir'])/'trajectory_target.gz';self.target=torch.tensor(retry(lambda:pickle.loads(gzip.decompress(targetfile.read_bytes()))['trajectory']),device='cuda',dtype=torch.float32);assert self.target.shape==(8,3) and torch.isfinite(self.target).all();data=self.inputs.one(c['global_index']);self.z=torch.tensor(data['z'],device='cuda')[None];self.mask=torch.tensor(data['mask'],device='cuda');self.aux=torch.tensor(data['aux'],device='cuda')[None]
  with torch.no_grad():plan=self.predict(None,c['token'],0)
  actual=np.load(read(c['base_case'])['arrays']['path'])['trajectories'][0];error=float(np.max(abs(plan.cpu().numpy()-actual)));assert error<2e-4,(c['token'],error)
  return dict(native=plan,native_error=error,feature=dict(frozen_prefix_proof=ref(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json'),target=ref(targetfile),only_GT_target_and_validated_post_cache_loaded=True))
 def predict(self,z,token,n=0):
  from b10_driver_teacher import sample_chain
  return sample_chain(self.head,self.z if z is None else z,self.aux,token,noise=n)[1]
 def edit(self,delta,cap):
  from r2_counterfactual import edited_value
  class View:
   prefix={'interface_post':self.z}
   def mask(_,block,group):return self.mask,True
  return edited_value(View(),'interface_post','valid_mean',delta,cap)
 def verify(self):
  for k,p in self.head.named_parameters():assert not p.requires_grad and p._version==self.versions[k],k
