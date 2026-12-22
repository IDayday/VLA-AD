"""Experimental D0-200 online training. Local torchrun. See SERVER_CODEX.md for gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
import chain28
import joint28
from schedule28 import Schedule

ARMS = ("native","fixed","iid","global","local","blend")
HERE = Path(__file__).resolve().parent
ARCHIVE = "7a307b4577d85a9c6079d20c8dc4e237fdf4571f4b8a75e76cc3880248774a59"


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def atom(path,obj):
    tmp = path.with_name(path.name+".partial")
    if path.suffix==".json":
        tmp.write_text(json.dumps(obj,allow_nan=False,indent=1)+"\n")
    else:
        torch.save(obj,tmp)
    tmp.replace(path)


def actor(a):
    return {"agent."+k:v.detach().cpu() for k,v in a.state_dict().items()
            if not k.startswith(("action_head.old_policy.","action_head.behavior_policy."))}


class Reader:
    """Use the original full feature cache, indexed by the current global row."""
    def __init__(self,frames):
        self.frames = frames
        self.order = None

    def read(self,j,n=2):
        t,e = [torch.stack(v) for v in zip(*(self.frames(int(i)) for i in self.order[j:j+n]))]
        check(len(t)==n and t.flatten(1).ne(0).any(1).all().item(),"incomplete tokens")
        return dict(last_hidden_state=t,history_trajectory=e[:,:12].reshape(n,4,3),
                    status_feature=e[:,12:20],high_command_one_hot=e[:,20:],
                    valid_len=torch.full((n,),t.shape[1],dtype=torch.long))


def check_outcome(s):
    check(s.ndim==3 and s.shape[1:]==(16,9) and torch.isfinite(s).all().item(),"16 simulated outcomes")
    n,d,p,t,c = s[...,1:6].unbind(-1)
    torch.testing.assert_close(n*d*(5*p+5*t+2*c)/12,s[...,0],atol=2.e-6,rtol=0)
    check(torch.equal((s[...,[1,2,4,5,6]]>=.999999).all(-1),s[...,7].bool()),"F mismatch")


def sync_gradients(params,world):
    if world==1:
        return
    # Every rank processes the same graph. Never silently skip a rank with disconnected gradients.
    has = torch.tensor([p.grad is not None for p in params],device=params[0].device,dtype=torch.int32)
    dist.all_reduce(has)
    check(((has==0)|(has==world)).all().item(),"different gradient paths across ranks")
    # Sequential reductions avoid materializing a second full DiT gradient.
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad)
            p.grad.div_(world)


def ramp(epoch):
    return .10-.05*min(epoch/5.,1.)


def four(a,pipe,j,keys,arm,alpha,epoch,probe,check_sampler=False):
    import sharing,grading
    from parity import device
    from intent_model import route
    h = a.action_head
    ids,pre,features = pipe.take(j)
    futures,batches = [],[]
    for slot in (0,2):
        x = device(features[slot//2].result(timeout=180))
        logits = route(a,x)
        z,eps = joint28.draws(logits,keys[j+slot:j+slot+2],arm)
        if arm=="native":
            ch,p = sharing.sample(h,x,z[:,0],eps[:,:16])
        else:
            ch,p = chain28.sample(h,x,z,eps[:,:16])
        if check_sampler:
            # Controlled noise parity on the original rollout before the first real update.
            with torch.no_grad():
                zz = logits.argmax(-1)
                innovations = eps[:,:16].clone()
                innovations[:,:,1:].clamp_(-4.,4.)
                old,plan = sharing.sample(h,x,zz,innovations)
                new,newplan = chain28.sample(h,x,zz[:,None].expand(-1,16),innovations)
                new[:,:,-1].clamp_(-h.final_action_clip_value,h.final_action_clip_value)
                torch.testing.assert_close(old,new,atol=3.e-5,rtol=2.e-5)
                torch.testing.assert_close(plan,newplan,atol=3.e-4,rtol=1.e-4)
        futures.extend(pipe.post(slot,p,ids,pre))
        batches.append((x,logits,z,ch,p,eps[:,16:]))
    vals = pipe.join(pre,futures,ids)
    check_outcome(vals)
    stats = []
    for b,(x,logits,z,ch,p,epsref) in enumerate(batches):
        s = vals[2*b:2*b+2]
        r = s[...,0].detach()
        if arm=="native":
            teacher = sharing.sample(h.old_policy,x,z[:,0],epsref)[0]
            logp,kl,bc = grading.terms(h,x,z[:,0],ch,teacher)
            adv,_,_ = grading.objective(h,p,s)
            adv = adv.reshape_as(r)
            pg = -(logp.reshape_as(r)*adv).mean()
            loss = pg + .02*kl + ramp(epoch)*bc
            exp = r.mean()
            route_kl = r.new_zeros(())
            moments = r.new_zeros(2)
        else:
            with torch.no_grad():
                # Frozen prior reads only the frozen features and original head.
                prior = h.old_policy.route(torch.cat([
                    x["last_hidden_state"].mean(dim=1,dtype=torch.float32),
                    x["history_trajectory"].flatten(1),x["status_feature"],x["high_command_one_hot"]
                ],1)).float()
                if check_sampler:
                    torch.testing.assert_close(logits,prior,rtol=2.e-5,atol=3.e-5)
            law = chain28.terms(h,x,z,ch)
            out = joint28.loss(arm,logits,prior,z,law,r,alpha,probe)
            loss,kl,route_kl,exp,adv,moments = [out[k] for k in
                ("loss","kl","route_kl","expected","advantage","moments")]
        check(torch.isfinite(loss).item(),"loss")
        (loss*(2./len(keys))).backward()
        with torch.no_grad():
            f = s[...,7]>.5
            w = f & (z==s[...,8])
            pos = adv>1.e-7
            entropy = -(logits.softmax(-1)*logits.log_softmax(-1)).sum(1).mean()
            stats.append(torch.stack([loss.detach(),exp,kl.detach(),route_kl.detach(),entropy,
                r.mean(),f.float().mean(),w.float().mean(),(w&(r>=.90)).float().mean(),
                pos.float().mean(),(pos&~f).float().mean(),(adv.abs()<1.e-7).float().mean(),
                r.max(1).values.mean(),*moments]))
    return torch.stack(stats).mean(0)


FIELDS = ("loss","estimated_policy_S","KL","route_KL","entropy","sampled_S","sampled_F",
          "sampled_W","sampled_W90","positive","positive_failed","no_signal","best16",
          "projection_numerator","projection_denominator")


def run(args):
    # Fork the simulator workers before touching CUDA or initializing NCCL.
    from pipeline import Pipeline
    from intent_grpo import build
    from export_bridge import checkpoint
    from records import Frames
    from sharing import optimize
    check(not torch.cuda.is_initialized(),"must fork before CUDA init")
    rank,world,local = (int(os.environ.get(k,str(v))) for k,v in
                        (("RANK",0),("WORLD_SIZE",1),("LOCAL_RANK",0)))
    check(world in (1,2,4,8,16),"64 scenes in groups of four")
    plan = Schedule.from_p1(os.environ["P1"],cohort=args.cohort,epochs=20,seed=args.seed)
    limit = plan.steps if args.until is None else args.until
    check(0<limit<=plan.steps,"stop outside training budget")
    folder = Path(os.environ["OUT"])/"long28"/(args.cohort+"-"+str(args.seed))/args.arm
    folder.mkdir(parents=True,exist_ok=True)
    frames = Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
    sparse = Path(os.environ["FEATURE_LOCAL"])/"rows.npy"
    if sparse.exists():
        check(np.isin(plan.rows,np.load(sparse,allow_pickle=False)).all(),"need complete cache")
    meta = json.loads((Path(os.environ["BANK_ROOT"])/"meta/train103.json").read_bytes())
    reader = Reader(frames)
    pipe = Pipeline(reader,meta)
    try:
        torch.cuda.set_device(local)
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if world>1:
            dist.init_process_group("nccl")
        ck,digest = checkpoint("D0",200)
        check(digest==ARCHIVE,"expected original D0-200 matched archive")
        a,settings = build(ck,"D0",{})
        a.cuda().eval()
        h = a.action_head
        check(not any(p.requires_grad for p in h.old_policy.parameters()),"frozen reference")
        train_route = args.arm not in ("native","fixed")
        h.route.requires_grad_(train_route)
        route = list(h.route.parameters()) if train_route else []
        rest = [p for k,p in a.named_parameters() if p.requires_grad and not k.startswith("action_head.route.")]
        params = rest+route
        check(len(rest)>0 and len(params)==sum(p.requires_grad for p in a.parameters()),"trainable partitions")
        probe = [p for p in h.model.final_layer.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params,lr=.0001,betas=(.9,.95),weight_decay=.0001,foreach=False)
        history = joint28.History()
        spec = dict(arm=args.arm,schedule=plan.report(),world=world,sha=digest,source=settings,
                    torch_version=str(torch.__version__),features=frames.digest,code={
                      f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                      for f in ("long28.py","credit28.py","chain28.py","schedule28.py","joint28.py")})
        check(json.loads(json.dumps(spec))==spec,"nonportable config")
        def snapshot(step):
            return dict(state_dict=actor(a),step=step,epoch=step//plan.per_epoch,arm=args.arm,sha=digest)
        resume = folder/"rolling.pt"
        start = 0
        if resume.is_file():
            saved = torch.load(resume,map_location="cpu",weights_only=True)
            check(saved["spec"]==spec,"resume config")
            start = plan.resume(saved["progress"])
            raw = {k.removeprefix("agent."):v for k,v in saved["state_dict"].items()}
            absent,extra = a.load_state_dict(raw,strict=False)
            check(not extra and all(n.startswith("action_head.old_policy.") for n in absent),"resume tensors")
            opt.load_state_dict(saved["opt"])
            history.num,history.den = saved["history"]
            del saved,raw
        else:
            cfg = folder/"config.json"
            if cfg.exists():
                check(json.loads(cfg.read_bytes())==spec,"configuration mismatch")
            if rank==0:
                atom(cfg,spec)
                atom(folder/"epoch00.ckpt",snapshot(0))
        if world>1:
            dist.barrier()
        check(start<=limit,"resume beyond stop")
        if start==limit:
            return
        with optimize(h,False):
            for step,rows,keys in plan.batches(rank,world,start):
                t = time.monotonic()
                epoch = step//plan.per_epoch
                now = step+1
                lr = joint28.rate(step,plan.steps)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                reader.order = rows
                alpha = history.value() if args.arm=="blend" else float(args.arm=="local")
                values = []
                for j in range(0,len(rows),4):
                    values.append(four(a,pipe,j,keys,args.arm,alpha,epoch,probe,step==0 and j==0))
                stats = torch.stack(values).mean(0)
                sync_gradients(params,world)
                if world>1:
                    dist.all_reduce(stats)
                    stats.div_(world)
                check(torch.isfinite(stats).all().item(),"nonfinite diagnostics")
                if args.arm=="blend":
                    history.update(stats[-2:].tolist())
                norm = lambda group: float(torch.nn.utils.clip_grad_norm_(
                    group,1.,error_if_nonfinite=True,foreach=False)) if group else 0.
                an,rn = norm(rest),norm(route)
                if step==0:
                    check(an>0 and (not train_route or rn>0),"gradient path")
                opt.step()
                save = now%plan.per_epoch==0 or now%128==0 or now==limit
                if rank==0:
                    row = dict(zip(FIELDS,stats.tolist()))
                    row.update(update=now,epoch=epoch+1,training_scores=now*1024,
                               actor_norm=an,route_norm=rn,lr=lr,alpha=alpha,
                               seconds=time.monotonic()-t,local_pairs=pipe.paired,local_fallback=pipe.fallback)
                    atom(folder/f"step{now:06}.json",row)
                    if now%64==0 or now<=2 or save:
                        print(json.dumps(row),flush=True)
                    if save:
                        snap = snapshot(now)
                        if now%plan.per_epoch==0:
                            atom(folder/f"epoch{now//plan.per_epoch:02}.ckpt",snap)
                        atom(resume,dict(state_dict=snap["state_dict"],progress=plan.state(now),
                             history=[history.num,history.den],spec=spec,opt=opt.state_dict()))
                        del snap
                if save and world>1:
                    dist.barrier()
                if now==limit:
                    break
    finally:
        pipe.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--cohort",choices=("full","fit"),default="full")
    p.add_argument("--seed",type=int,default=901931)
    p.add_argument("--until",type=int,help="absolute update, preserves the full 20-epoch schedule")
    run(p.parse_args())
