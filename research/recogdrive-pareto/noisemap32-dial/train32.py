"""R32. Launch from run.sh. Every optimizer sees the same global scene stream."""
import argparse
import copy
import json
import multiprocessing as mp
import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from sim32 import init_cpu, score
import chain28
import joint28
from feed32 import Plan, batch_input, design, gpu
from loss32 import FIELDS, update_loss
from io32 import retry_io
from runtime32 import settings


@contextmanager
def execution_context(head,profile):
    from sharing import optimize,transform
    with optimize(head,profile.get("graph_replay",False)), ExitStack() as stack:
        if profile.get("fast_dit_forward",False):
            if profile.get("graph_replay",False):
                raise ValueError("fast forward and graph replay are separate execution modes")
            for policy in (head,head.old_policy):
                stack.enter_context(patch.object(policy.model,"forward",
                                                 transform.__get__(policy.model)))
        yield


def prepared_batches(plan,rank,world,start,limit,io,enabled):
    if not enabled:
        for step,rows,keys in plan.batches(rank,world,start):
            if step>=limit:
                return
            yield step,rows,keys,None
        return
    batches = iter(plan.batches(rank,world,start))
    current = next(batches,None)
    future = io.submit(batch_input,current[1]) if current is not None else None
    while current is not None and current[0]<limit:
        following = next(batches,None)
        upcoming = (io.submit(batch_input,following[1])
                    if following is not None and following[0]<limit else None)
        yield current[0],current[1],current[2],future
        current,future = following,upcoming


def atomic(path, obj):
    def write():
        tmp = path.with_suffix(path.suffix+".partial")
        if path.suffix == ".json":
            tmp.write_text(json.dumps(obj, allow_nan=False)+"\n")
        else:
            torch.save(obj, tmp)
        tmp.replace(path)
    retry_io(write)


def restore_model(arm):
    from hydra.utils import instantiate
    from intent_grpo import Base, FixedRequestHead, resolved
    from intent_model import attach
    path = os.environ["D0_CKPT"]
    cfg, _ = resolved(path)
    pending = []
    with patch.object(Base, "_init_grpo", lambda h, c: pending.append(c)):
        agent = instantiate(cfg).cpu()
    attach(agent)
    h = agent.action_head
    h.__class__ = FixedRequestHead
    state = torch.load(path, map_location="cpu", weights_only=False)
    agent.load_state_dict({k.removeprefix("agent."):v
                           for k,v in state.get("state_dict",state).items()})
    # Only Stage 3 sampling math is needed. Scoring is external, via sim32.score.
    h._init_stage3_runtime(pending[0])
    h.old_policy = copy.deepcopy(h)
    h._freeze_policy(h.old_policy)
    for name, param in agent.named_parameters():
        if not name.startswith("action_head."):
            param.requires_grad_(False)
    h.route.requires_grad_(arm != "A")
    return agent.cuda().eval()


def snapshot(a, arm, step, plan):
    state = {"agent."+k:v.detach().cpu() for k,v in a.state_dict().items()
             if not k.startswith(("action_head.old_policy.","action_head.behavior_policy."))}
    return dict(arm=arm, epoch=step//plan.per_epoch, step=step, state_dict=state)


def sync(params, world, packed=True):
    if world == 1:
        return
    active = torch.tensor([p.grad is not None for p in params],
                          device="cuda", dtype=torch.int32)
    dist.all_reduce(active)
    if ((active>0)&(active<world)).any().item():
        raise RuntimeError("inconsistent gradient graph across ranks")
    if not packed:
        for param in params:
            if param.grad is not None:
                dist.all_reduce(param.grad)
                param.grad.div_(world)
        return
    grads = [p.grad for p in params if p.grad is not None]
    if grads:
        packed = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(packed)
        packed.div_(world)
        offset = 0
        for grad in grads:
            grad.copy_(packed[offset:offset+grad.numel()].view_as(grad))
            offset += grad.numel()


@torch.no_grad()
def collect(agent, pool, io, rows, keys, microbatch=2, reuse_gpu=False, timings=None, prepared=None):
    import intent_model
    # Retain CPU inputs for A's second pass, never stale responses from earlier steps.
    if prepared is not None:
        tic = time.monotonic()
        full = prepared.result()
        timings["input_wait"] += time.monotonic()-tic
        data = [(i,{k:v[i:i+microbatch] for k,v in full.items()})
                for i in range(0,len(rows),microbatch)]
    else:
        data = [(i,io.submit(batch_input, rows[i:i+microbatch])) for i in range(0,len(rows),microbatch)]
    parts = []
    for offset, job in data:
        tic = time.monotonic()
        host = job if isinstance(job,dict) else job.result()
        timings["input_wait"] += time.monotonic()-tic
        tic = time.monotonic()
        x = gpu(host)
        logits = intent_model.route(agent,x)
        z, eps = joint28.draws(logits,keys[offset:offset+microbatch],"global")
        chain, plans = chain28.sample(agent.action_head,x,z,eps[:,:16])
        sims = [pool.submit(score,(int(row),p)) for row,p in
                zip(rows[offset:offset+microbatch],plans.cpu().numpy())]
        parts.append(SimpleNamespace(host=host,z=z,chain=chain,sims=sims,old=None,offset=offset,
                                     x=x if reuse_gpu else None))
        timings["rollout_and_submit"] += time.monotonic()-tic
    return parts


def train_batch(a, opt, parts, arm, gate, rest, router, world, packed=True, timings=None):
    from intent_model import route
    h = a.action_head
    counters = []
    for sweep in range(2 if arm=="A" else 1):
        opt.zero_grad(set_to_none=True)
        logs = []
        for i, part in enumerate(parts):
            tic = time.monotonic()
            x = part.x if part.x is not None else gpu(part.host)
            logits = route(a,x)
            with torch.no_grad():
                prior = h.old_policy.route(torch.cat([
                    x["last_hidden_state"].mean(dim=1,dtype=torch.float32),
                    x["history_trajectory"].flatten(1),x["status_feature"],x["high_command_one_hot"]
                ],1)).float()
            law = chain28.terms(h,x,part.z,part.chain)
            timings["law_forward"] += time.monotonic()-tic
            if sweep == 0:
                tic = time.monotonic()
                part.s = torch.as_tensor(np.stack([j.result() for j in part.sims]),
                                         dtype=torch.float32,device="cuda")
                timings["score_wait"] += time.monotonic()-tic
                if arm=="A":
                    part.old = law["logp"].detach()
            tic = time.monotonic()
            loss, counts = update_loss(arm,logits,prior,part.z,law,part.s,
                                       gate[part.offset:part.offset+len(part.z)],part.old)
            (loss/len(parts)).backward()
            logs.append(counts.detach())
            timings["loss_and_backward"] += time.monotonic()-tic
        tic = time.monotonic()
        sync(rest+router,world,packed)
        timings["gradient_communication"] += time.monotonic()-tic
        def clip(params):
            if not params:
                return 0.
            return float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True,foreach=False))
        tic = time.monotonic()
        norms = [clip(rest),clip(router)]
        opt.step()
        total = torch.stack(logs).sum(0)
        if world > 1:
            dist.all_reduce(total)
        counters.append(dict(sums=dict(zip(FIELDS,total.tolist())), grad_norm=norms))
        timings["clip_optimizer_and_counters"] += time.monotonic()-tic
    return counters


def run(args):
    rank, world, local = (int(os.environ.get(k,v)) for k,v in
                        (("RANK",0),("WORLD_SIZE",1),("LOCAL_RANK",0)))
    arm = args.arm
    plan = Plan(args.seed)
    profile = settings()
    if os.environ.get("R32_PROFILE"):
        args.workers = int(profile["scoring_workers_per_rank"])
    microbatch = min(int(profile["microbatch"]),64//world)
    if microbatch <= 0 or (64//world)%microbatch:
        raise ValueError("microbatch must divide the per-rank scene count")
    gatebank = design("support") if arm in "CDEF" else None
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world>1:
        dist.init_process_group("nccl")
    stop_requested = [False]
    signal.signal(signal.SIGUSR1,lambda *_: stop_requested.__setitem__(0,True))
    a = restore_model(arm)
    h = a.action_head
    rest = [p for k,p in a.named_parameters() if p.requires_grad and
            not k.startswith("action_head.route.")]
    router = [p for p in h.route.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(rest+router,lr=.0001,betas=(.9,.95),weight_decay=.0001,foreach=False)
    resume = out/"rolling.pt"
    try:
        saved = torch.load(resume,map_location="cpu",weights_only=True)
    except FileNotFoundError:
        saved = None
    if saved is not None:
        start = int(saved["step"])
        a.load_state_dict({k.removeprefix("agent."):v for k,v in saved["state_dict"].items()},
                          strict=False)
        opt.load_state_dict(saved["opt"])
        del saved
    else:
        start = 0
        if rank==0:
            atomic(out/"config.json",dict(seed=args.seed,arm=arm,world=world,
                   steps=plan.steps,per_epoch=plan.per_epoch,epochs=20,
                   scenes_per_step=64,group_size=16,microbatch=microbatch,
                   sweeps=2 if arm=="A" else 1))
            atomic(out/"epoch00.ckpt",snapshot(a,arm,0,plan))
    if world>1:
        dist.barrier()
    limit = min(args.until or plan.steps,plan.steps)
    if start >= limit:
        return
    if rank==0:
        atomic(out/"runtime.json",dict(profile=profile,start_step=start,world=world,
               scoring_workers=args.workers,io_threads=profile["io_threads_per_rank"],
               microbatch=microbatch,accumulation=(64//world)//microbatch))
    process_profile_version = profile["version"]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
                             initializer=init_cpu) as pool, ThreadPoolExecutor(profile["io_threads_per_rank"]) as io, execution_context(h,profile):
        for step,rows,keys,prepared in prepared_batches(plan,rank,world,start,limit,io,
                                                       profile.get("prefetch_next_batch",False)):
            tic = time.monotonic()
            if step%32==0:
                incoming = [settings() if rank==0 else None]
                if world>1:
                    dist.broadcast_object_list(incoming,src=0)
                if incoming[0]["version"] != process_profile_version:
                    stop_requested[0] = True
                else:
                    profile = incoming[0]
                microbatch = min(int(profile["microbatch"]),64//world)
                if microbatch<=0 or (64//world)%microbatch:
                    raise ValueError("microbatch must divide the per-rank scene count")
            timings = dict.fromkeys(("input_wait","rollout_and_submit","law_forward",
                       "score_wait","loss_and_backward","gradient_communication",
                       "clip_optimizer_and_counters"),0.)
            lr = joint28.rate(step,plan.steps)
            for group in opt.param_groups:
                group["lr"] = lr
            gate = (torch.as_tensor(gatebank[rows].astype(bool).sum(1)>=2,device="cuda")
                    if gatebank is not None else torch.zeros(len(rows),device="cuda",dtype=torch.bool))
            parts = collect(a,pool,io,rows,keys,microbatch,profile["reuse_gpu_inputs"],timings,prepared)
            counters = train_batch(a,opt,parts,arm,gate,rest,router,world,
                                   profile["packed_gradients"],timings)
            del parts
            now = step+1
            stopping = torch.tensor(int(stop_requested[0]),device="cuda",dtype=torch.int32)
            if world>1:
                dist.all_reduce(stopping)
            stopping = bool(stopping.item())
            last = now % plan.per_epoch == 0
            save = last or now%128==0 or now==200 or now==limit or stopping
            if rank==0:
                log = dict(step=now,epoch=step//plan.per_epoch+1,arm=arm,seed=args.seed,
                           training_scores=now*1024,optimizer_steps=now*len(counters),
                           lr=lr,seconds=time.monotonic()-tic,sweeps=counters)
                log["microbatch"] = microbatch
                log["execution_profile"] = profile["version"]
                log["host_wall_seconds"] = timings
                subdir = out/"records"/("epoch%02d"%log["epoch"])
                subdir.mkdir(parents=True,exist_ok=True)
                atomic(subdir/f"step{now:06}.json",log)
                if save:
                    snap = snapshot(a,arm,now,plan)
                    if last:
                        atomic(out/f"epoch{now//plan.per_epoch:02}.ckpt",snap)
                    atomic(resume,dict(**snap,opt=opt.state_dict()))
                    del snap
                    print(json.dumps(log),flush=True)
                atomic(out/"progress.json",{k:log[k] for k in
                       ("step","epoch","arm","seed","training_scores","optimizer_steps")})
            if save and world>1:
                dist.barrier()
            if now>=limit or stopping:
                break
    return 75 if stopping else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm",required=True,choices=list("ABCDEF"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=901931)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--until",type=int,help="absolute last step, for queue time limits")
    try:
        raise SystemExit(run(p.parse_args()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

