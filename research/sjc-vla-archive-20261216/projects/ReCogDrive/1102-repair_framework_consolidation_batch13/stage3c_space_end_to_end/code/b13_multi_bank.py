"""Shared variable-K runtime, restricted to historically selected operator families."""
from b13_common import *
import pickle

class Bank:
    def __init__(self,K,fold):
        import torch
        from b13_expert_fit import modules
        _,ops=modules();self.K=K;self.methods=read(RUN/'MULTI_SPEC.json')['methods'];self.payload=pickle.loads(Path(read(RUN/f'expert_fitting/K{K}/fold{fold}/COMPLETE.json')['artifact']['path']).read_bytes());self.models=[]
        assert len(self.payload['experts'])==K
        for e in self.payload['experts']:
            saved=e['MLP'];model=None
            if 'mlp' in self.methods:
                assert saved is not None;model=ops.old.make_mlp(48,saved['seed'],'cpu');model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
            self.models.append(model)
    def shifts(self,mean,dose=1.5):
        import torch,numpy as np
        B=self.payload['basis'];x=mean.astype(np.float64)@B;D0=self.payload['D0'];out=[np.zeros(384,np.float32)]
        for method in self.methods:
            for j,e in enumerate(self.payload['experts']):
                if method=='centroid_D0':q=e['centroid_D0'].copy()
                else:
                    assert method=='mlp';saved=e['MLP'];value=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
                    with torch.no_grad():q=self.models[j](value)[0].numpy().astype(np.float64)*saved['D0']
                delta=(2*q)@B.T;norm=np.linalg.norm(delta)/np.sqrt(384.);delta*=min(1.,2*D0/max(float(norm),1e-20));out.append((dose*delta).astype(np.float32))
        result=np.stack(out);assert result.shape==(len(self.methods)*self.K+1,384) and np.isfinite(result).all();return result
