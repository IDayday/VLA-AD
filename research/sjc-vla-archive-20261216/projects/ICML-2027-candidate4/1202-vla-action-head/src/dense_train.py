"""Train one-shot VLA policies with exact full-vocabulary nearest-return objectives."""
import json
from pathlib import Path
import numpy as np
import torch

from dense_decision import ProbeGeometry
from direct_actor import trajectory_loss
from direct_finetune import train
from train_data import tensor

def prepare(cfg,device):
    path=Path(cfg.pack)
    receipt=json.loads((path/"complete.json").read_text())
    if receipt["scope"]!="TRAIN" or receipt["actions"]!=8192:raise ValueError("Dense TRAIN utility bank required")
    read=lambda key:np.load(path/(key+".npy"),mmap_mode="r",allow_pickle=False)
    if not np.isclose(read("coefficient")[cfg.teacher_column],cfg.teacher_reg):raise ValueError("Wrong teacher tie regularization")
    poses=tensor(read("poses"),device)
    data={"q":tensor(read("reward"),device),"order":tensor(read("order").astype(np.int16),device),
          "teacher":tensor(read("teachers")[:,cfg.teacher_column].astype(np.int32),device).long(),
          "poses":poses,"geom":ProbeGeometry(poses),"tokens":read("token"),"design":receipt}
    return np.arange(len(data["tokens"])),data

def step(model,latent,plan,idx,cases,data,cfg,rng):
    q=data["q"][idx]
    weight=cfg.pref_weight
    pref,regret,error=data["geom"].objective(plan,q,data["order"][idx],cfg.objective,cfg.margin,cfg.top_band,cfg.radius)
    cloning=trajectory_loss(plan,cases.gt[idx])
    distill=trajectory_loss(plan,data["poses"][data["teacher"][idx]])
    loss=(1-cfg.teacher_weight)*cloning+cfg.teacher_weight*distill+weight*pref
    return loss,dict(cloning=cloning,distillation=distill,preference=pref,finite_menu_regret=regret,identity_numerical_error=error)

if __name__=="__main__":
    train(prepare,step,["dense_decision.py","dense_train.py"])
