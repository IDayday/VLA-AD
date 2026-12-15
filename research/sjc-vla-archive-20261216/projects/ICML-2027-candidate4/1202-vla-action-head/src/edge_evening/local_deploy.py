"""Run the source-frozen continuous action head on the current G2 observation."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dense_eval import Base
from local_consensus import ROOT,predict_batch
from advantage import read,sha
def load_policy(checkpoint_path,device):
    f=read(Path(checkpoint_path));name=f["name"]
    if f["freeze"]!=sha(ROOT/"frozen-policy.json"):raise ValueError("Changed source selection")
    b=Base()
    @torch.inference_mode()
    def forward(z,q,u):
        p,_,s,_=b(z.cpu(),q.cpu(),u.cpu())
        return torch.from_numpy(predict_batch(p.numpy(),s.numpy(),[name])[name])
    return forward
