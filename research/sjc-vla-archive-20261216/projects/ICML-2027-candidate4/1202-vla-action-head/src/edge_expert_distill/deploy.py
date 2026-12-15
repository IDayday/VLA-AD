"""Emit the mean of frozen direct kinematic heads using the current G2 features."""
from pathlib import Path
import sys
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/"edge_evening"))
from menu import mean_pose
from label import OUT,read,sha
from edge_student.model import TrajectoryHead
def load_policy(checkpoint_path,device):
    j=read(Path(checkpoint_path))
    if j["frozen"]!=sha(OUT/"frozen-policy.json"):raise ValueError("Changed source-B nominee")
    heads=[]
    for filename,h in j["weights"].items():
        p=Path(filename)
        if sha(p)!=h:raise ValueError("Changed source-fitted weights")
        m=TrajectoryHead(192);m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));heads.append(m.eval())
    @torch.inference_mode()
    def forward(z,q,aux):
        return mean_pose(torch.stack([m(z.cpu(),q.cpu(),aux.cpu()) for m in heads],1),1)
    return forward
