"""Match starting gradient norm across full-bank decision losses on 256 fixed TRAIN scenes."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from calibrate_levels import model_outputs
from score_pack import label_proxy,PackedDriveSuprim
from dense_decision import ProbeGeometry

torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
corpus=Path("runtime/corpus-raw");load=lambda key:np.load(corpus/"TRAIN"/(key+".npy"),mmap_mode="r")
seed=270483;ids=np.sort(np.random.default_rng(seed).choice(len(load("token")),256,replace=False));head=Path("runs/raw-mechanism-v1/reversal-s1/weights.pt")
plans=model_outputs(corpus,head,ids);rows=load("label_row")[ids]
bank=PackedDriveSuprim("results/drivesuprim-pack");v1=np.load("results/dawam-v1-pack/TRAIN.npy",mmap_mode="r")
q=torch.from_numpy(np.array([.5*label_proxy(bank.targets_at("TRAIN",int(r)))+.5*v1[r,:,5].astype(np.float32) for r in rows]));order=q.argsort(1)
geom=ProbeGeometry(torch.tensor(np.array(bank.poses_2hz)))
modes=[("levels",.12,0.),("levels",.25,0.),("rank_levels",.25,0.),("single",.25,0.),("structured",.25,0.),
       ("soft_reward",.04,0.),("soft_reward",.25,0.),("soft_set",.25,0.),("winner",.25,0.),
       ("closest_high",.25,0.),("center",.25,0.),("ball",.08,0.),("ball",.08,.04),("ball",.08,.14)]
result={}
for mode,m,radius in modes:
    gradients=[];regrets=[];values=[]
    for i in range(0,len(q),16):
        select=slice(i,i+16);plan=plans[select].clone().requires_grad_(True)
        loss,regret,error=geom.objective(plan,q[select],order[select],mode,m,.1,radius)
        g,=torch.autograd.grad(loss,plan);gradients.extend((16*g.flatten(1).norm(dim=1)).tolist());regrets.append(regret.item());values.append(loss.item())
    norm=float(np.mean(gradients));target=.0313376509846421
    result[f"{mode}_{m}_{radius}"]=dict(mode=mode,margin=m,radius=radius,average_gradient=norm,mean_loss=float(np.mean(values)),
                                           nearest_regret=float(np.mean(regrets)),weight=float(np.clip(target/max(norm,1.e-7),.006,3.)))
receipt=dict(scope="TRAIN",scenes=len(q),actions=8192,seed=seed,tokens_sha256=hashlib.sha256(load("token")[ids].tobytes()).hexdigest(),
             initial_sha256=hashlib.sha256(head.read_bytes()).hexdigest(),target_gradient_norm=target,modes=result)
Path("records/dense-gradient-calibration.json").write_text(json.dumps(receipt,indent=2)+"\n")
print({k:round(v["weight"],3) for k,v in result.items()})
