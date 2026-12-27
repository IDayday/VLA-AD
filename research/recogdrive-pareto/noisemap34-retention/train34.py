"""A scoped adapter to the existing R32 loop. No R32 state or source writes.
New arms reuse E sampling, route loss, KL, LR, distributed sync and snapshots.
"""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import engine34 as eng
from retention34 import Dual, actor_coeff


def extra_loss(lp, coefficient):
    import torch
    c=torch.as_tensor(coefficient,device=lp.device,dtype=lp.dtype)
    return -(c.detach()*lp).sum(-1).mean()/120.


class Run:
    def __init__(self, name, out):
        import train32 as tr
        self.name=name
        self.control=Dual(name)
        self.base_loss=tr.update_loss
        self.core_step=tr.train_batch
        self.collect=tr.collect
        self.atomic=tr.atomic
        with np.load(eng.root()/"private/reference/frozen.npz",allow_pickle=False) as f:
            self.mask,self.ref,self.scale=f["mask"],f["ref"],f["scale"]
        old=out/"rolling.pt"
        if old.exists():
            state=tr.torch.load(old,map_location="cpu",weights_only=True)
            self.control.restore(state["r34"])
            if self.control.steps!=state["step"]:
                raise RuntimeError("optimizer and dual steps differ")

    def rollout(self,a,pool,io,rows,*args):
        self.rows=rows
        return self.collect(a,pool,io,rows,*args)

    def loss(self,arm,logits,prior,z,law,s,gate,old):
        # R32 calls once per microbatch in row order. The current reward cannot
        # affect a dual weight until after the globally synchronized update.
        base,counts=self.base_loss("E",logits,prior,z,law,s[:,:,:9],gate,old)
        part=next(self.parts)
        ix=self.rows[part.offset:part.offset+len(z)]
        y=s.detach().cpu().numpy()
        c,t=actor_coeff(y,self.mask[ix],self.ref[ix],self.scale,self.control.weights)
        self.stats+=t
        return base+extra_loss(law["logp"],c),counts

    def step(self,a,opt,parts,arm,gate,rest,router,world,*args,**kwargs):
        import torch
        self.parts=iter(parts)
        self.stats=np.zeros((3,6),dtype=float)
        data=self.core_step(a,opt,parts,"E",gate,rest,router,world,*args,**kwargs)
        totals=torch.as_tensor(self.stats,device="cuda",dtype=torch.float32)
        if world>1:
            torch.distributed.all_reduce(totals)
        total=totals.cpu().numpy()
        data[0]["retention"]={"sums":total.tolist(),"lambda_used":self.control.weights.tolist()}
        self.control.advance(total)
        return data

    def save(self,path,obj):
        if "arm" in obj:
            obj=dict(obj,arm=self.name)
        if path.name=="rolling.pt":
            obj=dict(obj,r34=self.control.state())
        self.atomic(path,obj)


def main():
    import torch.distributed as dist
    import train32 as tr
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=["G0","G1","G2"],required=True)
    p.add_argument("--seed",type=int,default=901931)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--until",type=int,default=None,help="absolute number of batches for time limits")
    args=p.parse_args()
    label=args.arm
    if label=="G0" and args.seed==901931:
        print("G0 seed901931 reads completed R32 E artifacts directly")
        return 0
    args.out=eng.root()/f"private/seed{args.seed}/training/{label}"
    args.arm="E"
    try:
        if label=="G0":
            return tr.run(args)
        r=Run(label,args.out)
        with patch.multiple(tr,score=eng.score34,collect=r.rollout,train_batch=r.step,
                            update_loss=r.loss,atomic=r.save):
            return tr.run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__=="__main__":
    raise SystemExit(main())

