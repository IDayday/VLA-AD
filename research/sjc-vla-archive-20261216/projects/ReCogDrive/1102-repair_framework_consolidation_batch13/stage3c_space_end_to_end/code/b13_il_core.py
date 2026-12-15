"""Explicit own-Base auxiliary factory for IL or continued RL; no implicit legacy head."""
from b13_common import *
import collections
def workflow_root(cfg):return Path(cfg.get('workflow_root',ROOT/'stage1_workflow'))
class Data:
 def __init__(self,cfg):
  import numpy as np
  if cfg.get('base_family') in ['IL_V1','CONTINUED_RL','FRONT_CONTROL','MIXED_RL']:assert cfg.get('driver_conditions') and cfg.get('native_head_source')
  self.cfg=cfg;self.K=int(cfg['K']);self.candidates=self.K+1;self.meta=read(cfg.get('data_manifest',str(NV/'resources/DATA.json')));d=read(cfg.get('driver_conditions',str(RUN/'input_cache_post/v1/COMPLETE.json')));self.mapping=np.load(d['mapping'],mmap_mode='r');self.paths=d['shards'];self.opened=collections.OrderedDict();self.delta=np.load(cfg['delta_path'],mmap_mode='r');assert self.delta.shape==(len(self.meta['rows']),self.candidates,384)
  self.probe=np.load(cfg.get('probe_path',str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy')),mmap_mode='r');assert len(self.probe)==len(self.meta['rows']);t=read(cfg['behavior_teacher']);p=np.load(t['teacher_final']['path']);self.ids=p['indices'].copy();self.final_states=p['final_states'].copy();self.where={int(i):j for j,i in enumerate(self.ids)};count=cfg.get('teacher_count',32768);assert len(self.ids)==count and self.final_states.shape==(count,self.candidates,8,3) and set(self.ids)<=set(self.meta['indices'][cfg.get('auxiliary_training_population','TRAIN')])
 def batch(self,ids):
  import numpy as np,torch
  z=[];mask=[];aux=[]
  for i in ids:
   shard,offset=map(int,self.mapping[int(i)])
   if shard not in self.opened:
    p=Path(self.paths[shard]);self.opened[shard]={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ['z','mask','aux']}
    if len(self.opened)>24:self.opened.popitem(last=False)
   row=self.opened[shard];z.append(np.array(row['z'][offset]));mask.append(np.array(row['mask'][offset]));aux.append(np.array(row['aux'][offset]))
  arrays=dict(z=np.stack(z),mask=np.stack(mask),aux=np.stack(aux),delta=np.array(self.delta[list(ids)],np.float32)*np.float32(self.cfg.get('delta_multiplier',1.)),probe=np.array(self.probe[list(ids)],np.float32))
  if all(int(i) in self.where for i in ids):arrays['target']=np.array(self.final_states[[self.where[int(i)] for i in ids]],np.float32)
  return {k:torch.from_numpy(v) for k,v in arrays.items()}
def make_model(cfg):
 import torch
 from b10_process_model import Model as Original
 from b11_three_span_model import Model as Three
 from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
 class Auxiliary(Original):
  def __init__(self):
   torch.nn.Module.__init__(self);self.cfg=cfg;source=read(cfg.get('native_head_source',str(RUN/'behavior_teacher/COMPLETE.json')))['weights'];assert sha(source['path'])==source['sha256'];saved=torch.load(source['path'],map_location='cpu',weights_only=False)
   with torch.random.fork_rng(devices=[]):
    torch.manual_seed(cfg['seed']);head=ReCogDriveDiffusionPlanner(saved['config']);head.load_state_dict(saved['state'],strict=True)
   for module in head.modules():
    if hasattr(module,'_set_cos_sin_cache') and module.max_seq_len_cached<2800:module._set_cos_sin_cache(2800,module.inv_freq.device)
   head.requires_grad_(True);head.feature_encoder.requires_grad_(False);head.eta.requires_grad_(False)
   with torch.random.fork_rng(devices=[]):
    torch.manual_seed(cfg['seed']+119);noise=torch.nn.Linear(9,384,bias=False);torch.nn.init.zeros_(noise.weight)
   self.bridge=torch.nn.ModuleDict(dict(head=head,noise=noise));aa=head.ddim_alphas.detach().float();ap=head.ddim_alphas_prev.detach().float();sigma=torch.sqrt(((1-ap)/(1-aa)*(1-aa/ap)).clamp_min(0)).clamp_min(.0001);self.register_buffer('native_sigma',sigma);self.register_buffer('span_A',torch.zeros(3));self.register_buffer('span_B',torch.zeros(3));self.set_calls(3);self.head.eval()
  def set_calls(self,calls):
   assert calls==3;self.calls=3;aa=self.head.ddim_alphas.detach().float();starts=aa[[0,2,4]];ends=torch.stack([aa[2],aa[4],aa.new_tensor(1.)]);self.span_A=torch.sqrt(ends/starts);self.span_B=torch.sqrt(1-ends)-self.span_A*torch.sqrt(1-starts);self.span_timesteps=[int(self.head.ddim_t[k]) for k in [0,2,4]]
  def forward(self,e):return Three.forward(self,e,teacher_forced=False)
 return Auxiliary()
