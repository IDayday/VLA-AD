"""Predict one of the current high-scoring complete plans using a fixed behavioral reference."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from credible_ties import Base,readout,ROOT,read,sha

def load_policy(checkpoint_path,device):
    m=read(Path(checkpoint_path));k=m["name"]
    if sha(ROOT/"frozen-policy.json")!=m["frozen"]:raise ValueError("Changed behavioral indifference rule")
    model=Base();rads=read(ROOT/"source-radius.json")["radii"]
    @torch.inference_mode()
    def predict(z,q,aux):
        a=aux.cpu();p,_,prior,_=model(z.cpu(),q.cpu(),a)
        idx=readout(p.numpy(),prior.numpy(),a.numpy(),rads,[k])[k]
        return p[torch.arange(len(p)),torch.from_numpy(idx)]
    return predict
