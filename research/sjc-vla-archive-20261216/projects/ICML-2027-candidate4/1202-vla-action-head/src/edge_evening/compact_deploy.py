"""Run a two-seed direct policy on the current VLM observation."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from menu import TASK,mean_pose,sha
from edge_student.model import TrajectoryHead
import json

def load_policy(checkpoint_path,device):
    d=json.loads(Path(checkpoint_path).read_bytes());root=TASK/"runtime/edge-feasible-imitation"
    if sha(root/"frozen-policy.json")!=d["frozen"]:raise ValueError("Changed direct policy nomination")
    heads=[]
    for file,h in d["files"].items():
        w=Path(file)
        if sha(w)!=h:raise ValueError("Changed direct policy weights")
        m=TrajectoryHead(192);m.load_state_dict(torch.load(w,weights_only=True,map_location="cpu"));heads.append(m.eval())
    @torch.inference_mode()
    def run(z,q,aux):
        z,q,aux=z.cpu(),q.cpu(),aux.cpu()
        return mean_pose(torch.stack([m(z,q,aux) for m in heads],1),1)
    return run
