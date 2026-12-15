"""IL-native conditional D48 shifts, computed from the already loaded Z."""
import pickle
from pathlib import Path
import numpy as np


class ConditionalMLP:
    def __init__(self,library):
        import torch
        from k1_math_v1 import make_mlp
        self.payload=pickle.loads(Path(library['conditional_operator_payload']['path']).read_bytes())
        self.models=[]
        for row in self.payload['operators']:
            saved=row['snapshot'];model=make_mlp(48,saved['width'],saved['seed'])
            model.load_state_dict(saved['model']);model.eval().requires_grad_(False);self.models.append(model)
        self.torch=torch

    def delta(self,z,mask):
        selected=z[0][mask].float();assert len(selected)>0
        mean=selected.mean(0).cpu().numpy().astype(np.float64)
        basis=self.payload['basis'];coordinate=(mean-self.payload['center'])@basis
        output=[np.zeros(384,np.float32)];D0=self.payload['D0']
        for model,row in zip(self.models,self.payload['operators']):
            saved=row['snapshot'];x=((coordinate-saved['mean'])/saved['scale']).astype(np.float32)
            with self.torch.no_grad():q=model(self.torch.from_numpy(x)[None])[0].numpy().astype(np.float64)*saved['D0']
            physical=(2.*q)@basis.T;rms=np.linalg.norm(physical)/np.sqrt(384.)
            physical*=min(1.,2.*D0/max(float(rms),1e-20))
            output.append((row['lambda_fixed']*physical).astype(np.float32))
        value=np.stack(output)[None]
        assert np.isfinite(value).all()
        return value
