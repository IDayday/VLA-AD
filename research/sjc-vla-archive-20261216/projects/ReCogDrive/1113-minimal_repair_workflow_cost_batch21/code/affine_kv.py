"""Optional fixed-bias expert KV factorization; original-G head is untouched."""
class AffineKV:
 def __init__(self,head):
  self.enabled=False;self.affine=False;self.values={};self.hits=0;self.projections={};self.mask=None;self.delta=None;self.checked=set()
  for name,module in head.model.named_modules():
   if not hasattr(module,'to_k') or not hasattr(module,'to_v'):continue
   for part in ['to_k','to_v']:
    layer=getattr(module,part);old=layer.forward;ident=name+'.'+part
    def forward(x,_old=old,_key=ident,_layer=layer):
     if not self.enabled or x.ndim!=3 or x.shape[1]!=2800:return _old(x)
     key=(_key,x.data_ptr(),tuple(x.shape),x._version)
     if key in self.values:self.hits+=1;return self.values[key]
     if self.affine and self.delta is not None and x.shape[0]==self.delta.shape[0]:
      import torch
      if _key not in self.checked:
       ix=torch.arange(0,2800,175,device=x.device);expected=x[:1,ix]+self.mask[:,ix,None].to(x.dtype)*self.delta[:,None]
       error=float((x[:,ix]-expected).abs().max());assert error<2e-5,(_key,error);self.checked.add(_key)
      if _key not in self.projections:
       self.projections[_key]=torch.nn.functional.linear(self.delta,_layer.weight,None)
      self.values[key]=_old(x[:1])+self.mask[0,:,None].to(x.dtype)[None]*self.projections[_key][:,None]
     else:self.values[key]=_old(x)
     return self.values[key]
    layer.forward=forward
 def set_context(self,mask,delta):self.mask=mask;self.delta=delta[0]
 def begin(self,enabled):self.values.clear();self.enabled=enabled;self.hits=0
 def end(self):self.enabled=False;self.values.clear()
