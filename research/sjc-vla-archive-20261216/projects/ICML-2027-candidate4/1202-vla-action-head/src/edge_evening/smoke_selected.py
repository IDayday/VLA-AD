"""Exercise the immutable online policy on the exact original native camera features."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from menu import TASK,NAMES,sha
from selection import ROOT,read,store,load_menu
from deploy import load_policy
sys.path.insert(0,str(TASK/"src/edge_full_controls"))
from features import bound_train,past_state

def main():
    torch.set_num_threads(1)
    lock=read(ROOT/"frozen-policy.json");name=lock["transfer_nomination"]
    manifest=ROOT/"policies"/name/"policy.json"
    m,ids,_,binding=bound_train("sft-g2","fit")
    with np.load(ROOT/"smoke-menu/fit/part-00.npz") as f:where=f["rows"];ref=f["poses"]
    x=m.gather(where);aux=torch.from_numpy(past_state(ids[where]));rows=np.arange(len(where))
    raw=load_policy(manifest,"cpu")(x["z"],x["query"],aux).numpy()
    d=np.linalg.norm(ref[:,:,:,:2]-raw[:,None,:,:2],axis=-1).max(2);mind=d.min(1)
    if mind.max()>.03 or raw.shape!=(8,8,3):raise ValueError("Live actor returns a different physical menu")
    p=ROOT/"policies"/name/"online-smoke.json"
    store(p,dict(rows=len(where),feature_plan=binding,max_xy_difference_from_PPU_menu_m=float(mind.max()),nearest_arms=[NAMES[k] for k in d.argmin(1)],
                 lock=sha(ROOT/"frozen-policy.json"),manifest=sha(manifest),plugin=sha(Path(__file__).with_name("deploy.py"))))
if __name__=="__main__":main()
