"""One read-only R36 model, one panel shard. Run under run.sh."""
import argparse
from pathlib import Path
import os
import sys
import time
import numpy as np
from couple36 import ARMS, SEED, broad, independent, tapes
from replay36 import pilot, leaves
from events36 import sat_margin
from panel36 import root, read, task_rows, private_row, CHECKPOINTS


def load_agent(model):
    import torch
    from panels import checkpoint
    import train32
    arm, epoch = CHECKPOINTS[model]
    agent = train32.restore_model("A")
    # B epoch00 is the R32 D0 export. A's two snapshots reside on the b node.
    archive = torch.load(checkpoint(arm,epoch),map_location="cpu",weights_only=True)
    weights = {k.removeprefix("agent."):v for k,v in archive["state_dict"].items()}
    missing,extra = agent.load_state_dict(weights,strict=False)
    if extra or any(not k.startswith(("action_head.old_policy.","action_head.behavior_policy."))
                    for k in missing):
        raise RuntimeError("unexpected R32 actor format")
    agent.eval().requires_grad_(False)
    return agent


def prepare(agent, row, pool):
    import torch
    from intent_model import route
    from physical36 import r28_tail
    from feed32 import sample_input
    start = time.monotonic()
    x = sample_input(row)
    arr = lambda a: torch.as_tensor(a, device=x["last_hidden_state"].device)
    with torch.no_grad():
        top = np.argsort(-route(agent,x)[0].cpu().numpy(),kind="stable")[:2].copy()
        eps = arr(broad(row))
        tail = r28_tail(agent.action_head,x,arr(np.arange(8))[None],eps[None,:,:4])
        chain, plan = tail.rollout(eps[:,4],eps[:,5])
    p = plan.cpu().numpy()
    return (start,row,x,top,chain.cpu().numpy(),p,pool.submit(pilot,row,p,top))


def respond(agent, item, pool):
    import torch
    from physical36 import r28_tail, sensitivity, proxy
    start,row,x,top,p_chain,p_plan,work = item
    events, subset, scores, yaw = work.result()
    t0 = time.monotonic()
    req = np.repeat(top,2)
    z = np.repeat(req,2)
    device = x["last_hidden_state"].device
    def arr(a):
        return torch.as_tensor(a,device=device)
    def cpu(v):
        return v.detach().float().cpu().numpy()
    seed = independent(row)
    ev = [events[i//2] for i in range(4)]
    # Missing target? Track only a 2 s longitudinal response, never invent a collision.
    event_mask = np.asarray([e is not None for e in ev])
    t = np.array([.1*(e.index+1) if e else 2. for e in ev],dtype="f")
    n = np.array([e.normal if e else (-np.cos(yaw),-np.sin(yaw)) for e in ev],dtype="f")
    margins = np.array([e.margin if e else 0. for e in ev],dtype="f")
    def estimate(w,e5):
        m,s = proxy(tail,probe,arr(w.astype("f")),arr(p_plan[req]),arr(margins),e5=arr(e5))
        return cpu(m),cpu(s)
    tail = r28_tail(agent.action_head,x,arr(req)[None],arr(seed[None,:,0,:4]))
    probe = sensitivity(tail,tail.template,arr(t),arr(n),yaw)
    d = cpu(probe.direction)
    gain = cpu(probe.gain)
    active = cpu(probe.valid).astype(bool)
    noise, aux = tapes(row,d,estimate,active,event_mask)
    # Each arm executes the unmodified actor; no edits to final plans.
    plans, chains = [], []
    with torch.no_grad():
        for tag in ARMS:
            eps = arr(noise[tag].reshape(8,6,8,3))
            path = r28_tail(agent.action_head,x,arr(z)[None],eps[None,:,:4])
            ch,pl = path.rollout(eps[:,4],eps[:,5])
            chains.append(cpu(ch).reshape(4,2,6,8,3))
            plans.append(cpu(pl).reshape(4,2,8,3))
    plans = np.stack(plans)
    scored = pool.submit(leaves,row,plans,events,subset)
    store = dict(row=row,top=top,requests=z,pilot_chain=p_chain,pilot_plan=p_plan,
                 pilot_scores=scores,chain=np.stack(chains),plans=plans,
                 active=active,gain=gain,axis_world=n,event_mask=event_mask,
                 final_clip=float(agent.action_head.final_action_clip_value),
                 pilot_fault=np.array([bool(e and e.pilot_fault) for e in ev]),event_s=t,event_m=margins,
                 seed=SEED,arms=ARMS,tail_seconds=time.monotonic()-t0,
                 **{k:np.stack([aux[a][k] for a in ARMS]) for k in aux["P"]})
    return start,store,events,subset,scored


def finish(item,model):
    from io32 import retry_io
    from engine34 import save_array
    start,store,events,subset,scored = item
    scores,tracked,rows = scored.result()
    # Local-only arrays for reconstructing diagnostics. Keep tokens out of archives.
    truth = np.zeros((len(ARMS),4,2))
    for i in range(4):
        e = events[i//2]
        if e is not None:
            truth[:,i] = sat_margin(tracked[:,i,:,e.index],subset[e.actor_id][e.index])[0]
        else:
            # World displacement along initial negative forward direction, relative to leaf 0.
            delta = tracked[:,i,1,19,:2]-tracked[:,i,0,19,:2]
            truth[:,i,1] = delta @ store["axis_world"][i]
    if any(set(r)!=set(rows[0]) for r in rows):
        raise ValueError("inconsistent event metric schema")
    detail = {"pair_"+k:np.asarray([r[k] for r in rows],float).reshape(len(ARMS),4) for k in rows[0]}
    path = private_row(model,int(store["row"]))
    retry_io(lambda: save_array(path,**store,**detail,tracked=tracked,scores=scores,truth=truth,
                                 wall_latency_s=time.monotonic()-start))


def run(a):
    # Match R35 Stage 3 imports. No model, optimizer or reference is written.
    from engine34 import cpu_pool
    rows = task_rows(read(),a.part,a.shard)[0]
    remain = [int(i) for i in rows if not private_row(a.model,int(i)).exists()]
    if not remain:
        return 0
    import torch
    import train32
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count()!=1:
        raise RuntimeError("schedule a single visible GPU per worker")
    agent = load_agent(a.model)
    with cpu_pool(a.workers) as pool, train32.execution_context(agent.action_head,{}):
        for off in range(0,len(remain),a.workers):
            if (root()/"YIELD").exists():
                return 75
            # Pipeline pilots and CPU simulation without mixing requests between rows.
            batch = [prepare(agent,r,pool) for r in remain[off:off+a.workers]]
            outputs = [respond(agent,q,pool) for q in batch]
            for item in outputs:
                finish(item,a.model)
    return 0


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=CHECKPOINTS)
    p.add_argument("part",choices=("cal","rep"))
    p.add_argument("shard",type=int,choices=(0,1))
    p.add_argument("workers",type=int)
    a=p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    sys.exit(run(a))
