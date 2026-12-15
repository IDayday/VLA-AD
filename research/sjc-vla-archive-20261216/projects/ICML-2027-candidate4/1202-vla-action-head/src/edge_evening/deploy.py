"""Deploy a DESIGN-frozen candidate4 policy from a shared causal Edge observation."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selection import Decisions,Menu,ROOT,read,sha

def load_policy(checkpoint_path,device):
    lock=ROOT/"frozen-policy.json";identity=read(Path(checkpoint_path));which=identity["method"]
    if sha(lock)!=identity["lock_sha256"] or which not in read(lock)["formal_arms"]:raise ValueError("Invalid frozen policy identity")
    device=torch.device(device)
    menu=Menu().to(device).eval();decisions=Decisions(device)
    @torch.inference_mode()
    def predict(z,query,aux):
        p,c=menu(z.to(device),query.to(device),aux.to(device));index,_=decisions.indices(p,c,[which])
        return p[torch.arange(len(p),device=p.device),index[which]]
    return predict
