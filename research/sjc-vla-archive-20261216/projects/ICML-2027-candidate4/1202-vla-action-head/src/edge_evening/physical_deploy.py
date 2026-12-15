"""Deploy one source-frozen physical readout on its actual selected trajectory."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from physical_eval import ROOT,read,sha,states,trajectories
from dense_eval import Base

def load_policy(checkpoint_path,device):
    m=read(Path(checkpoint_path));name=m["name"]
    if m["frozen"]!=sha(ROOT/"frozen-policy.json"):raise ValueError("Changed physical readout selection")
    base=Base();nets=states()
    @torch.inference_mode()
    def forward(z,q,aux):
        aux=aux.cpu();p,x,s,_=base(z.cpu(),q.cpu(),aux);sl=s.mean(-1).argmax(1);r=torch.arange(len(p))
        return trajectories(x[r,sl][:,None],aux,p[r,sl],p[:,64],nets,[name])[name]
    return forward
