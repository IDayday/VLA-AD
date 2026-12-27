"""R34-3. Paired gradients on frozen checkpoints. No optimizer or policy writes.
Only raw dot products, sums, numerators and denominators leave the worker.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import engine34 as eng


def gram(losses,params):
    import torch
    vectors=[]
    for key,f in losses.items():
        gs=torch.autograd.grad(f,params,retain_graph=True,allow_unused=True)
        if all(g is None for g in gs):
            raise RuntimeError("unconnected probe "+key)
        vectors.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                  for p,g in zip(params,gs)]).detach().float())
    x=torch.stack(vectors)
    return dict(order=list(losses),dots=(x@x.T).cpu().tolist())


def sums(z):
    return z.detach().float().sum(0).cpu().tolist()


def probe(a,part,idx,evidence):
    import torch
    import chain28,credit28
    from intent_model import route
    from feed32 import design
    from dial_pair_credit import terms
    h=a.action_head
    x=part.x
    logits=route(a,x)
    pi=logits.float().softmax(-1)
    y=torch.as_tensor(eng.batch_scores(part),dtype=torch.float32,device=logits.device)
    b=len(idx)
    q=y[...,0].reshape(b,8,2)
    w=((y[...,7]>.5)&(y[...,8]==part.z)).reshape(b,8,2)
    law=chain28.terms(h,x,part.z,part.chain)
    lp=law["logp"].reshape(b,8,2)
    s=torch.as_tensor(design("support")[idx].astype(bool),device=lp.device)
    gate=(s.sum(1)>=2).float()
    u=q*w
    m=credit28.stratified(logits,lp,q,within=0.)
    y2=torch.as_tensor(evidence,device=lp.device)
    bucket=((y2[...,7]>.5)&(y2[...,8]==part.z)).reshape(b,8,2).sum(-1)
    common=pi.detach()[:,:,None]*m["advantage"].detach()/2
    kl=law["kl"].reshape(b,8,2).mean(-1)
    policy={"PDMS":common}
    path={"PDMS":m["execution_loss"]/120,
          "KL":.02*(kl*pi.detach()).sum(1).mean()}
    routes={"PDMS":m["route_loss"]}
    info=dict(n=b,eligible=gate.sum().item(),pi=sums(pi),supported=sums(s),
              two_pass_match=sums(w.all(2)),pass_match=sums(w.sum(2)),
              phys=sums(y[...,9].reshape(b,8,2).sum(2)),
              known=sums(y[...,10].reshape(b,8,2).sum(2)),
              kl=sums(kl),weighted_kl=sums(kl*pi.detach()),credit={})
    for name,mode in (("E","set_only"),("F","pair")):
        _,per,c=terms(pi.detach(),u.detach(),gate,mode)
        policy[name]=.05*c.detach()
        path[name]=-(policy[name]*lp).sum((1,2)).mean()/120
        if name=="F":
            routes[name]=-.05*(per.detach()*pi).sum(1).mean()
        info["credit"][name]=dict(positive=sums((c>0).sum(2)),
                                  mass=sums(c.sum(2)),mass_sq=sums(c.square().sum(2)))
    # Stratify credit on an independent pair of draws. Never stratify a
    # two-success coefficient by its own inputs.
    info["bins"]=[]
    for count in (0,1,2):
        k=(bucket==count)&s&(gate[:,None]>.5)
        t=dict(pilot_hits=count,n=sums(k),pi=sums(pi*k),kl=sums(kl*k),
               W_hits=sums(w.sum(2)*k),both=sums(w.all(2)*k))
        for name,c in policy.items():
            t[name+"_active"]=sums((c!=0).sum(-1)*k)
            t[name+"_abs_mass"]=sums(c.abs().sum(-1)*k)
        info["bins"].append(t)
    # A reproducible named DiT block, chosen without using outcomes.
    candidates=[(k,p) for k,p in h.model.named_parameters() if p.requires_grad and p.numel()<=2000000]
    if not candidates:
        raise RuntimeError("no trainable DiT projection, adapt the block once for all arms")
    block=candidates[-4:]
    info["block"]=[k for k,_ in block]
    for j in (1,2,3):
        for key,c in policy.items():
            path[f"{key}_{j}"]=-(lp[:,j]*c[:,j]).sum(1).mean()/120
    info["actor"]=gram(path,[p for _,p in block])
    info["route"]=gram(routes,[p for p in h.route.parameters() if p.requires_grad])
    return info


def main():
    import train32 as tr
    import torch
    from runtime32 import settings
    from feed32 import design
    p=argparse.ArgumentParser()
    p.add_argument("--arm",required=True,choices=["D0","E","F","G0","G1","G2"])
    p.add_argument("--epoch",type=int,required=True)
    p.add_argument("--seed",type=int,default=901931)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(340003)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows=eng.d0rows()
    support=design("support")[rows].astype(bool)
    eligible=rows[support[:,1]&support[:,3]]
    rng=np.random.default_rng(340003)
    enriched=rng.permutation(eligible)[:128]
    samples=np.concatenate([enriched,rng.permutation(np.setdiff1d(rows,enriched))[:256-len(enriched)]])
    a=eng.selected(args.arm,args.epoch,args.seed)
    stage=f"{args.arm}-e{args.epoch:02}-s{args.seed}"
    with eng.cpu_pool(args.workers) as pool, ThreadPoolExecutor(2) as io, \
         tr.execution_context(a.action_head,settings()),patch.object(tr,"score",eng.score34):
        for i in range(0,len(samples),8):
            dest=eng.root()/f"public/grad/{stage}/b{i//8:03}.json"
            if dest.exists():
                continue
            idx=samples[i:i+8]
            part,=tr.collect(a,pool,io,idx,eng.tape(idx,3),8,True,eng.times())
            pilot,=tr.collect(a,pool,io,idx,eng.tape(idx,4),8,False,eng.times())
            evidence=eng.batch_scores(pilot)
            del pilot
            data=probe(a,part,idx,evidence)
            eng.put(dest,dict(arm=args.arm,epoch=args.epoch,seed=args.seed,
                              batch=i//8,stream=3,bin_stream=4,feedback=32*len(idx),
                              enriched=max(0,min(8,len(enriched)-i)),**data))


if __name__=="__main__":
    main()

