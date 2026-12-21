"""Optional matched execution probe. No route fitting, simulation or development data in the optimizer."""
import argparse
from pathlib import Path
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import fit26
from execution27 import Adapter, denoise_loss
from heads import check
from learn23 import atomic
from targets27 import pairs


class Targets(torch.utils.data.Dataset):
    def __init__(self,tr,index,arm):
        self.tr,self.index,self.arm = tr,index,arm

    def __len__(self):
        return len(self.index["i"])

    def __getitem__(self,item):
        j,_ = item
        i,z,k = (self.index[a][j] for a in ("i","z",self.arm))
        t,e = self.tr.frames(self.tr.ids[i])
        return t,e,int(z),self.tr.p[i,k,z].astype("f")


def fit(agent,ds,device,steps,batch,workers):
    from records import StepBatches
    torch.manual_seed(19)
    net = Adapter().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01)
    loader = DataLoader(ds,batch_sampler=StepBatches(len(ds),steps,batch,19,0,1),num_workers=workers)
    curve = []
    for i,b in enumerate(loader,1):
        torch.manual_seed(19+i)
        t,e,z,target = (v.to(device) for v in b)
        opt.zero_grad(set_to_none=True)
        loss = denoise_loss(agent,net,t,e,z,target)
        check(torch.isfinite(loss).item(),"nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if i==1:
            check(norm.item()>0,"zero gradient at initialization")
        opt.step()
        if i==1 or i%128==0 or i==steps:
            with torch.no_grad():
                delta = net(t,e,z)
                check(torch.isfinite(delta).all().item(),"invalid conditioning")
                curve.append(dict(step=i,loss=loss.item(),grad_norm=norm.item(),
                                  residual_rms=delta.square().mean().sqrt().item(),
                                  saturated_fraction=(delta.abs()>.019).float().mean().item()))
            print(curve[-1],flush=True)
    return net,curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm",choices=["good","control"],required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    out = Path(os.environ["OUT"])
    dest = out/("smoke" if args.smoke else "execution")/args.arm
    tr,_,_,_,cfg = fit26.data("dense")
    src = out/"targets/targets.private.npz"
    index,stats = pairs(tr.y)
    with np.load(src,allow_pickle=False) as f:
        check(f["generator_sha"].item()==cfg["sha"] and f["rows_sha"].item()==cfg["rows"],"target table")
        for k,v in index.items():
            np.testing.assert_array_equal(f[k],v)
    batch = 16
    check(stats["pairs"]>=batch,"not enough matched cells")
    import extract
    extract.device()
    agent,digest = extract.checkpoint("full",200)
    check(digest==cfg["sha"],"wrong D0")
    steps = 2 if args.smoke else 1024
    dest.mkdir(parents=True,exist_ok=False)
    ds = Targets(tr,index,args.arm)
    net,curve = fit(agent,ds,torch.device("cuda"),steps,batch,args.workers)
    meta = dict(arm=args.arm,steps=steps,batch=batch,seed=19,paired_cells=len(ds),
                target_sha=fit26.bank.file_digest(src),generator_sha=digest)
    atomic(dest/"adapter.pt",dict(meta=meta,weights=net.state_dict()))
    atomic(dest/"fit.json",dict(meta=meta,curve=curve,sha=fit26.bank.file_digest(dest/"adapter.pt")))


if __name__=="__main__":
    main()
