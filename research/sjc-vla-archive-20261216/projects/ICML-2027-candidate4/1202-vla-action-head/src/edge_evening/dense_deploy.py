"""Execute a fixed dense counterfactual scorer on the current observation."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dense_eval import Base,Rank,ROOT,read,sha

def load_policy(checkpoint_path,device):
    m=read(Path(checkpoint_path));which=m["name"]
    if m["frozen"]!=sha(ROOT/"frozen-policy.json"):raise ValueError("Changed source-domain selection")
    b=Base();h=Rank()
    @torch.inference_mode()
    def predict(z,q,aux):
        p,x,prior,low=b(z.cpu(),q.cpu(),aux.cpu());ix=h(x,prior,low,[which])[which]
        return p[torch.arange(len(p)),ix]
    return predict
