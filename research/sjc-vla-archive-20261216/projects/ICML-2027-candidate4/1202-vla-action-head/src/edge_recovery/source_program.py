"""Apply the source-trained recovery head without source perturbations or teachers at inference."""
import sys
from pathlib import Path
import torch
T=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(T/"src/edge_evening"),str(T/"src/edge_expert_distill")]
from label import sha,read
from menu import mean_pose
from edge_student.model import TrajectoryHead

def load_policy(checkpoint_path,device):
    p=Path(checkpoint_path);meta=read(p)
    if meta["frozen"]!=sha(p.parents[2]/"frozen-policy.json"):raise ValueError("Source selection changed")
    nets=[]
    for fn,h in meta["weights"].items():
        w=Path(fn)
        if sha(w)!=h:raise ValueError("Trained weights changed")
        m=TrajectoryHead(192);m.load_state_dict(torch.load(w,weights_only=True,map_location="cpu"));nets.append(m.eval())
    @torch.inference_mode()
    def run(z,q,u):
        return mean_pose(torch.stack([m(z.cpu(),q.cpu(),u.cpu()) for m in nets],1),1)
    return run
