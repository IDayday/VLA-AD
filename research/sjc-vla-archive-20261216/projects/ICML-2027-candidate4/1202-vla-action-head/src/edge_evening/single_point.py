"""Matched World4Scorer point student using exactly the source-frozen CPU forward."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from menu import TASK,sha
from edge_student.model import TrajectoryHead
import json
def load_policy(checkpoint_path,device):
    p=Path(checkpoint_path);meta=json.loads(p.with_name("complete.json").read_bytes())
    if meta["weights_sha256"]!=sha(p):raise ValueError("Changed World4Scorer point weights")
    m=TrajectoryHead(192);m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));m.eval()
    @torch.inference_mode()
    def predict(z,q,aux):return m(z.cpu(),q.cpu(),aux.cpu())
    return predict
