"""Frozen original IL suffix, exact input-gradient optimization, isolated B21 writes."""
from b21_native_setup_v1 import *

class Model:
    def __init__(self,condition_manifest=None):
        import torch,numpy as np
        from b13_il_library import Inputs
        from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
        cfg=core_config('GT');self.conditions=condition_manifest or cfg['driver_conditions']
        self.inputs=Inputs(self.conditions)
        proof=read(cfg['native_head_source']);saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False)
        self.head=ReCogDriveDiffusionPlanner(saved['config']);self.head.load_state_dict(saved['state'],strict=True)
        self.head=self.head.float().cuda().eval().requires_grad_(False)
        self.GT=np.load(B16/'stage2_native_posttraining_v1/cache/REAL_GT.npy',mmap_mode='r')
        self.versions={k:p._version for k,p in self.head.named_parameters()}
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def prepare(self,case):
        import torch,numpy as np
        i=case['global_index'];d=self.inputs.one(i)
        self.z=torch.tensor(d['z'],device='cuda')[None]
        self.mask=torch.tensor(d['mask'],device='cuda').bool()
        self.aux=torch.tensor(d['aux'],device='cuda')[None]
        self.target=torch.tensor(self.GT[i].copy(),device='cuda')
        with torch.no_grad():native=self.predict(None,case['token'])
        source=read(NV/'il_baseline/predictions/TRAIN'/case['token']/'COMPLETE.json')
        reference=np.load(source['artifact']['path'])['trajectories'][0]
        error=float(abs(native.cpu().numpy()-reference).max());assert error<2e-4,(i,error)
        return dict(native=native.detach(),native_error=error)
    def predict(self,z,token,n=0):
        from b10_driver_teacher import sample_chain
        return sample_chain(self.head,self.z if z is None else z,self.aux,token,noise=n)[1]
    def edit(self,delta,cap):
        from r2_counterfactual import edited_value
        owner=self
        class View:
            prefix={'interface_post':owner.z}
            def mask(self,block,group):return owner.mask,True
        return edited_value(View(),'interface_post','valid_mean',delta,cap)
    def verify(self):
        assert all(not p.requires_grad and p.grad is None and p._version==self.versions[k] for k,p in self.head.named_parameters())
