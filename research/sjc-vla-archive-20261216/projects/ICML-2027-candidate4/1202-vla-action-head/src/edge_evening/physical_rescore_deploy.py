"""Run the source-nominated scorer directly on the newly generated feasible trajectories."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from physical_rescore import ROOT, geometries, new_menu, sha, read
from physical_rescore_eval import Readout
from dense_eval import Base

def load_policy(checkpoint_path,device):
    manifest=read(Path(checkpoint_path))
    if manifest["frozen"]!=sha(ROOT/"frozen-policy.json"):
        raise ValueError("The development nomination changed")
    name=manifest["name"]
    base=Base()
    _, motion=geometries()
    rank=Readout([name])
    @torch.inference_mode()
    def predict(z,q,aux):
        u=aux.cpu()
        _,x,_,_=base(z.cpu(),q.cpu(),u)
        p,updated,before,after=new_menu(x,u,motion,base.generator.value)
        chosen=rank(updated,before,after,[name])[name]
        return p[torch.arange(len(p)),chosen]
    return predict
