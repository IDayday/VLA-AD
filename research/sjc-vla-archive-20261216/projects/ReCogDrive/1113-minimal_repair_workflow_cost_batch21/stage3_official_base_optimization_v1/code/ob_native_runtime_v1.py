"""Unmodified official Agent.compute_trajectory, with outer bytes/RNG/timing only."""
from ob_common_v1 import *
import contextlib,io,types,importlib,inspect


class Runtime:
 def __init__(self):
  setup('native');import torch
  package=read(ROOT/'source_audit/OFFICIAL_PACKAGE_V1.json')
  for item in package['files']:assert ref(item['path'])['sha256']==item['sha256']
  parent=types.ModuleType('b21s3_native');parent.__path__=[str(ROOT/'source_audit/upstream')];sys.modules[parent.__name__]=parent
  module=importlib.import_module('b21s3_native.recogdrive_agent')
  from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
  model=read(W/'1102-navsim_v2_epdms_evaluation/il_baseline/resources/MODEL.json')
  assert ref(model['checkpoint']['path'])==model['checkpoint']
  begin=time.perf_counter()
  self.agent=module.ReCogDriveAgent(trajectory_sampling=TrajectorySampling(num_poses=8,interval_length=.5),
   vlm_path=model['VLM'],checkpoint_path=model['checkpoint']['path'],cam_type='single',vlm_type='internvl',
   dit_type='small',sampling_method='ddim',cache_mode=False,cache_hidden_state=False,grpo=False,vlm_size='small')
  self.agent.initialize();self.agent.eval();self.trace=None;self.capture=False;self.captured={};self.handles=[]
  assert isinstance(self.agent.backbone.model.language_model.lm_head,torch.nn.Linear)
  assert self.agent.action_head.ddim_steps==5 and not self.agent.cache_hidden_state and not self.agent.cache_mode
  # Compare all loaded head tensors with the previously accepted original IL
  # head, rather than trusting strict=False in the upstream initializer.
  source=read(read(S2/'manifests/PROTOCOL.json')['entries']['IL_BASE']['config']['path'])['native_head_source']
  d=read(source);state=torch.load(d['weights']['path'],map_location='cpu',weights_only=False)['state']
  actual=self.agent.action_head.state_dict();assert actual.keys()==state.keys()
  for name,value in actual.items():assert torch.equal(value.cpu(),state[name]),('official_head_mismatch',name)
  del state,actual
  self.module=module
  self.old_load=module.load_image
  def load(*args,**kwargs):
   if self.trace is None:return self.old_load(*args,**kwargs)
   with self.trace.host('official_image_decode_preprocess'):return self.old_load(*args,**kwargs)
  module.load_image=load
  for label,sub in [('official_backbone_with_vocab_logits',self.agent.backbone),('official_visual',self.agent.backbone.model.vision_model)]:
   stack=[]
   def before(m,args,_label=label,_stack=stack):
    if self.trace is not None:
     cm=self.trace.device(_label);cm.__enter__();_stack.append(cm)
   def after(m,args,result,_stack=stack):
    if self.trace is not None:_stack.pop().__exit__(None,None,None)
   self.handles+=[sub.register_forward_pre_hook(before),sub.register_forward_hook(after)]
  def inputs(m,args,kwargs):
   if self.capture:
    self.captured['VLM_inputs']={k:v.detach().cpu().clone() for k,v in kwargs.items() if isinstance(v,torch.Tensor)}
  def hidden(m,args,result):
   if self.capture:self.captured['last_hidden']=result.hidden_states[-1].detach().float().cpu().clone()
  self.handles+=[self.agent.backbone.model.register_forward_pre_hook(inputs,with_kwargs=True),self.agent.backbone.register_forward_hook(hidden)]
  self.old_get_action=self.agent.action_head.get_action
  def action(*args,**kwargs):
   if self.trace is None:return self.old_get_action(*args,**kwargs)
   with self.trace.device('official_G5_with_interface'):return self.old_get_action(*args,**kwargs)
  self.agent.action_head.get_action=action
  torch.cuda.synchronize();self.load_seconds=time.perf_counter()-begin
  self.metadata=dict(status='LOADED_UNMODIFIED_OFFICIAL_IL_AGENT_NATIVE_PATH',upstream=ref(ROOT/'source_audit/OFFICIAL_PACKAGE_V1.json'),
   original_IL=ref(W/'1102-navsim_v2_epdms_evaluation/il_baseline/resources/MODEL.json'),loaded_head_exact=True,
   official_compute_trajectory=True,cache_mode=False,cache_hidden_state=False,
   lm_head_kept=True,hidden_states_all_layers_returned=True,head_cross_step_cache=False,
   no_CrossKV_AffineKV_custom_chain_or_custom_compilation=True,
   official_compile_decorators_preserved=True,
   head_dtype=str(next(self.agent.action_head.parameters()).dtype),backbone_dtype=str(next(self.agent.backbone.parameters()).dtype),
   load_wall_seconds=self.load_seconds,parameters=sum(p.numel() for p in self.agent.parameters()),
   original_head_parameters=sum(p.numel() for p in self.agent.action_head.parameters()),
   default_backend_configuration=dict(vision=str(getattr(self.agent.backbone.model.vision_model.config,'use_flash_attn',None)),
    language=str(getattr(self.agent.backbone.model.language_model.config,'_attn_implementation',None))),
   model_sources={c.__name__:ref(inspect.getfile(c)) for c in [type(self.agent),type(self.agent.backbone),type(self.agent.action_head),type(self.agent.action_head.model),type(self.agent.backbone.model),type(self.agent.backbone.model.language_model)]})

 def run(self,payload,noise=0,capture=False):
  import torch,numpy as np
  from PIL import Image
  from b11_e2e_runtime import Trace,observations
  original_open=Image.open;case=payload['case'];path=case['images'][0]
  def same_bytes(fp,*args,**kwargs):
   if isinstance(fp,(str,Path)) and str(fp)==path:return original_open(io.BytesIO(payload['jpeg'][0]),*args,**kwargs)
   return original_open(fp,*args,**kwargs)
  Image.open=same_bytes
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();trace=Trace();self.trace=trace;self.capture=capture;self.captured={}
  try:
   seed=int(hashlib.sha256(f'{case["token"]}|20261008|{noise}'.encode()).hexdigest()[:8],16)
   torch.cuda.manual_seed(seed)
   with trace.host('available_state_to_AgentInput'):
    features,_,_=observations(case);history=features['history_trajectory'].numpy();raw=case['raw_states']
    egos=[types.SimpleNamespace(ego_pose=p,driving_command=f['driving_command'],ego_velocity=f['ego_dynamic_state'][:2],ego_acceleration=f['ego_dynamic_state'][2:]) for p,f in zip(history,raw)]
    cameras=[types.SimpleNamespace(cam_f0=types.SimpleNamespace(image=path)) for _ in raw]
    agent_input=types.SimpleNamespace(ego_statuses=egos,cameras=cameras)
   # The complete official feature builder, original path decoding, prompt,
   # full backbone forward and native get_action execute without replacement.
   trajectory=self.agent.compute_trajectory(agent_input).poses
   result=trace.finish()
   result.update(index=case['index'],noise=noise,seed=seed,trajectory=np.asarray(trajectory).tolist(),
    official_native_path=True,storage_read_ms=payload['storage_read_ms'])
   return result
  finally:
   self.trace=None;self.capture=False;Image.open=original_open

 def close(self):
  self.module.load_image=self.old_load
  self.agent.action_head.get_action=self.old_get_action
  for handle in self.handles:handle.remove()

