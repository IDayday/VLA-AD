"""Additive R35 counters. No fitting, ranking or model selection."""
import argparse
from pathlib import Path
import os
import numpy as np
from panel35 import cuts
from sampler35 import LAWS, REQUESTS, KEYS


def accumulate(data, masks, logs):
    out = []
    for name, m in masks.items():
        for log in np.unique(logs[m]):
            sel = m & (logs == log)
            out.append(dict(log=int(log), stratum=name, n=int(sel.sum()),
                            sums={k:np.asarray(v)[sel].sum(axis=0).tolist() for k,v in data.items()}))
    return out


def joint(y):
    """Last two axes are [request, key]. Exclude diagonal for independent draws."""
    y = np.asarray(y, bool)
    n = y.sum(-1)
    matched = y.all(-2).sum(-1)
    cross = n[...,0] * n[...,1] - matched
    return dict(same=matched, cross=cross, both_any=(n>0).all(-1),
                both_repeat=(n>=2).all(-1), zero=n==0,
                hist=n[...,None]==np.arange(y.shape[-1]+1))


def events(x):
    # probe34.events expects [row,request,key]. Fold extra law axes into row.
    from probe34 import events as ev
    shape = x["actual"].shape
    z = ev({k:x[k].reshape(-1,2,8) for k in
            ("actual","passed","score","source_state_velocity","known","success","decel")})
    return {k:v.reshape(shape) for k,v in z.items()}


def measures(x):
    z = events(x)
    d = {k:v.sum(-1) for k,v in z.items()}
    for k in ("score","progress","nc","dac","ttc","comfort","mid_known"):
        d[k] = x[k].astype(float).sum(-1)
    for k in ("speed_delta","drop2","mad_v0"):
        ok = z["speed"] if k=="speed_delta" else x["mid_known"].astype(bool)
        d[k] = np.where(ok, x[k], 0.).sum(-1)
    for k in ("physical","phys_pass","phys_high","upper_high","W90"):
        d.update({k+"_"+j:v for j,v in joint(z[k]).items()})
    # A score-blind separation measure, a separate score-qualified measure.
    both = z["speed"].all(-2)
    dv = x["speed_delta"][...,0,:] - x["speed_delta"][...,1,:]
    d["paired_speed_n"] = both.sum(-1)
    d["response_numerator"] = np.where(both, z["decel"][...,1,:].astype(int) -
                                               z["decel"][...,0,:].astype(int), 0).sum(-1)
    d["dv_gap"] = np.where(both, dv, 0.).sum(-1)
    mid = x["mid_known"].astype(bool).all(-2)
    d["paired_mid_n"] = mid.sum(-1)
    d["drop_gap"] = np.where(mid,x["drop2"][...,1,:]-x["drop2"][...,0,:],0.).sum(-1)
    ok = both & z["passed"].all(-2) & (x["score"]>=.90).all(-2)
    d["both_qualified"] = ok.sum(-1)
    d["qualified_dv_gap"] = np.where(ok,dv,0.).sum(-1)
    d["qualified_positive"] = (ok & (dv>0)).sum(-1)
    return d


def paired_fields(x):
    d = measures(x)
    z = events(x)
    for k in ("physical","phys_pass","phys_high","W90"):
        y = z[k]
        for name, ref in (("train",0),("deploy",1)):
            d[k+"_and_"+name] = (y & y[:,ref:ref+1]).sum(-1)
    for k in ("raw_sigma","step_std","noise_clip_frac","step_in_mse"):
        d[k] = x[k].astype(float).sum(-2)
    d["clip_frac"] = x["clip_frac"].sum(-1)
    xy = x["plans"][...,:2].astype(float)
    dist = np.linalg.norm(xy - xy[:,1:2],axis=-1)
    d["ade_to_deploy"] = dist.mean(-1).sum(-1)
    d["fde_to_deploy"] = dist[..., -1].sum(-1)
    return d


def paired(root, arm):
    from panels import save_json
    from runner35 import row_path
    with np.load(root/"private/panel.npz") as panel:
        rows, logs, masks = panel["rows"], panel["log"], cuts(panel)
    # Never mix model generations or publish per-row traces.
    def load_one(i):
        with np.load(row_path(root, arm, int(i))) as d:
            return {k:d[k] for k in d.files if k not in ("row","keys","requests","laws")}
    try:
        q = [load_one(i) for i in rows]
    except FileNotFoundError:
        return 75
    x = {k:np.stack([a[k] for a in q]) for k in q[0]}
    fields = paired_fields(x)
    save_json(root/f"public/paired/{arm}.json.gz",
              dict(schema="paired35-v1", arm=arm, laws=LAWS, requests=REQUESTS, keys=KEYS,
                   logical_scores=int(len(rows)*len(LAWS)*16),
                   groups=accumulate(fields,masks,logs)))
    return 0


def held(root, panel, arm, epoch, workers):
    from panels import Panel, checkpoint, save_json
    from feed32 import design
    from replay33 import read_np
    from probe34 import cohorts, name, decode, KEYS as OLD_KEYS
    task = name(panel,901931,arm,epoch)
    dest = root/"public/paired_holdout"/(task+".json.gz")
    if dest.exists():
        return 0
    p = Panel(panel)
    pos, masks, _ = cohorts(p, design("split"))
    # Only the explicit supplemental arms can be decoded by this worker.
    extra = ((arm in ("A","B") and epoch==20) or
             (arm=="E" and epoch in (5,10) and panel=="dev"))
    older = Path(os.environ["OUT34"])/"private/probe"/task
    own = root/"private/backfill"/task
    if extra:
        own.mkdir(parents=True,exist_ok=True)
        missing = [int(i) for i in pos if not (older/f"{i}.npz").exists()
                   and not (own/f"{i}.npz").exists()]
        if missing:
            decode(p,missing,own,checkpoint(arm,epoch),workers)
    def fetch(i):
        path = older/f"{i}.npz"
        return read_np(own/path.name if extra and not path.exists() else path)
    try:
        records = [fetch(int(i)) for i in pos]
    except FileNotFoundError:
        return 75
    x = {k:np.stack([r[k] for r in records]) for k in records[0]}
    fields = measures(x)
    save_json(dest,dict(schema="holdout35-v1", panel=panel, arm=arm, epoch=epoch,
                        keys=OLD_KEYS, requests=REQUESTS,
                        populations={k:int(m.sum()) for k,m in masks.items()},
                        logical_slots=int(len(pos)*16),
                        generated_here=int(sum((own/f"{int(i)}.npz").exists() for i in pos)*16),
                        groups=accumulate(fields,masks,p.logs[pos])))
    return 0


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["paired","held"])
    p.add_argument("--arm",required=True,choices=["D0","A","B","E","F","G1","G2"])
    p.add_argument("--epoch",type=int,default=20)
    p.add_argument("--panel",choices=["dev","extra"],default="dev")
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    root=Path(os.environ["OUT35"])
    if a.mode=="paired":
        if a.arm not in ("D0","E"):
            p.error("paired requires D0 or E")
        raise SystemExit(paired(root,a.arm))
    raise SystemExit(held(root,a.panel,a.arm,a.epoch,a.workers))
