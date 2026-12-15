"""Frozen new G5 with its own recalculated post384 conditions; no old language outputs."""
from b19_common import *

class Reader:
    def __init__(self,branch):
        import numpy as np
        self.branch=branch;self.root=branch_root(branch)
        self.gt=np.load(NATIVE/'cache/REAL_GT.npy',mmap_mode='r')
        self.data=read(NV/'resources/DATA.json');self.inputs=None
        complete=self.root/'input_cache_post/v1/COMPLETE.json'
        if complete.exists():
            proof=read(complete);self.mapping=np.load(proof['mapping'],mmap_mode='r');self.shards=proof['shards'];self.inputs={}
    def one(self,index):
        import torch,numpy as np
        case=self.data['rows'][index]
        if self.inputs is not None:
            shard,offset=map(int,self.mapping[index])
            if shard not in self.inputs:
                self.inputs[shard]={k:np.load(Path(self.shards[shard])/(k+'.npy'),mmap_mode='r') for k in ['z','mask','aux']}
                if len(self.inputs)>24:del self.inputs[next(iter(self.inputs))]
            d={k:np.array(v[offset]) for k,v in self.inputs[shard].items()};source=self.root/'input_cache_post/v1/COMPLETE.json'
        else:
            source=self.root/'input_cache_post/v1/DSW/cases'/case['token']/'COMPLETE.json';proof=read(source)
            assert proof['index']==index and proof['source']==ref(self.root/'base/SOURCE_SELECTION_V1.json')
            d={k:np.load(Path(proof['folder'])/(k+'.npy')) for k in ['z','mask','aux']}
        assert d['z'].shape==(2800,384) and d['z'].dtype==np.float32
        assert d['mask'].shape==(2800,) and d['aux'].shape==(24,)
        return (torch.tensor(d['z']),torch.tensor(d['mask']).bool(),torch.tensor(d['aux']).float(),
            torch.tensor(self.gt[index].copy()).float(),source)

def load_head(branch,device='cuda'):
    import torch
    from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
    proof=read(branch_root(branch)/'base/COMPLETE.json');assert ref(proof['weights']['path'])==proof['weights']
    package=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False)
    model=ReCogDriveDiffusionPlanner(package['config']);model.load_state_dict(package['state'],strict=True)
    for k,v in package['native_runtime_overrides'].items():setattr(model,k,v)
    return model.float().to(device).eval().requires_grad_(False)

class Model:
    def __init__(self,branch):
        import torch
        self.branch=branch;self.root=branch_root(branch);self.head=load_head(branch);self.reader=Reader(branch)
        self.data=self.reader.data;self.baseline=read(self.root/'base/BASELINE.json');self.identity=ref(self.root/'base/COMPLETE.json')
        self.versions={k:p._version for k,p in self.head.named_parameters()}
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def prepare(self,case):
        import numpy as np
        i=case['global_index'];assert self.data['rows'][i]['token']==case['token']
        z,mask,aux,target,source=self.reader.one(i)
        self.z=z[None].cuda();self.mask=mask.cuda();self.aux=aux[None].cuda();self.target=target.cuda()
        native=self.predict(None,case['token'],0)
        reference=read(Path(self.baseline['populations'][case['population']]['root'])/'generation/cases'/case['token']/'COMPLETE.json')
        expected=np.load(reference['array']['path'])[0];error=float(np.max(abs(native.detach().cpu().numpy()-expected)))
        assert error<2e-4,(self.branch,i,error)
        return dict(native=native.detach(),native_error=error,feature=dict(index=i,token=case['token'],post_source=str(source),model=self.identity))
    def predict(self,edited,token,n=0):
        from b10_driver_teacher import sample_chain
        return sample_chain(self.head,self.z if edited is None else edited,self.aux,token,noise=n)[1]
    def edit(self,delta,cap):
        from r2_counterfactual import edited_value
        owner=self
        class View:
            prefix={'interface_post':owner.z}
            def mask(self,block,group):return owner.mask,True
        return edited_value(View(),'interface_post','valid_mean',delta,cap)
    def verify(self):
        for k,p in self.head.named_parameters():assert not p.requires_grad and p._version==self.versions[k],k
