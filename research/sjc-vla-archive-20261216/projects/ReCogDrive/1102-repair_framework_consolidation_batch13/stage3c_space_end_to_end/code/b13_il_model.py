"""Original released IL, exact cached input/mask and differentiable action suffix."""
from b13_common import *
class Model:
 def __init__(self):
  import torch
  from worker import load_model
  from transformers import AutoTokenizer
  from types import SimpleNamespace
  self.cfg=read(B1/'configs/repair_final_baseline.json');source=read(IL/'resources/MODEL.json');self.cfg['checkpoint']=source['checkpoint']['path'];self.cfg['checkpoint_sha256']=source['checkpoint']['sha256']
  self.agent,self.identity=load_model(self.cfg);torch.backends.cudnn.allow_tf32=False
  tok=AutoTokenizer.from_pretrained(source['VLM'],trust_remote_code=True,use_fast=False)
  self.backbone=SimpleNamespace(tokenizer=tok,img_context_token_id=tok.convert_tokens_to_ids('<IMG_CONTEXT>'))
  self.versions={k:p._version for k,p in self.agent.named_parameters()}
 def prepare(self,row):
  import torch,numpy as np
  from worker import load_features
  from r2_cached_interfaces import from_cached
  f,target,identity=load_features(row,self.cfg)
  with torch.no_grad():hidden=from_cached(self,f,int(row['global_index']))
  self.features=f;self.hidden=hidden;self.target=target.cuda().float();self.mask=self.inputs['attention_mask'].bool()[0];self.z=self.prefix['interface_post']
  assert self.z.shape[-1]==384 and self.z.shape[1]==2800
  with torch.no_grad():native=self.predict(None,row['token'],0)
  old=read(W/f'1010-il_baseline/results/official_il/navtrain/S0/records/{row["token"]}.json')
  err=float(abs(native.cpu().numpy()-np.asarray(old['trajectory'],np.float32)).max());assert err<2e-4,(row['token'],err)
  return dict(feature=identity,native=native.detach(),native_error=err)
 def predict(self,z,token,n=0):
  from r2_counterfactual import predict_gradient
  return predict_gradient(self,self.features,self.hidden,z,seed(token,n))
 def edit(self,delta,cap):
  from r2_counterfactual import edited_value
  # This adapter exposes precisely the historical valid-token mask contract.
  class View:
   prefix={'interface_post':self.z}
   def mask(_,block,group):return self.mask,True
  return edited_value(View(),'interface_post','valid_mean',delta,cap)
 def verify(self):
  for k,p in self.agent.named_parameters():assert not p.requires_grad and p._version==self.versions[k],k
