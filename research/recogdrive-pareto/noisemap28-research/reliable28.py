"""K=1 matched supervision. See --help. No candidate is decoded or scored by this policy."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT/k) for k in ("noisemap27-intent-policy", "noisemap26-visual-scorer",
                 "noisemap25-decision-audit", "noisemap24-intent-scorer", "noisemap23-scorer")]
import policy27 as p
from heads import check

ARCHIVE = ROOT/"noisemap27-intent-results/data"
ARMS = ("repeat","partition")
RECIPES = {"repeat":"repeat_2_of_3_W90_else_mean_CE_smoothing_0.02",
           "partition":"CE_W_Fother_fail_plus_conditional_BCE_S"}


def events(y):
    """0 = passes and matches, 1 = passes but other class, 2 = fails checks."""
    passed = y[...,7] == 1
    matches = y[...,8] == torch.arange(8,device=y.device)
    return torch.where(passed, (~matches).long(), 2)


def repeat_target(y):
    score = y[...,0]
    eligible = (((events(y)==0) & (score>=.9)).sum(1)>=2)
    allowed = eligible | ~eligible.any(1,keepdim=True)
    return score.mean(1).masked_fill(~allowed,-1).argmax(1)


def objective(out,y,arm):
    check(y.shape==(len(out),3,8,9),"three draws per request")
    if arm=="repeat":
        check(out.shape==(len(y),8),"repeat output")
        return F.cross_entropy(out.float(),repeat_target(y),label_smoothing=.02,reduction="none")
    check(arm=="partition" and out.shape==(len(y),8,6),"partition output")
    k = events(y)
    prob, val = out.float().chunk(2,-1)
    # Each draw contributes one CE and one conditional BCE. Empty events have no value loss.
    categorical = -prob.log_softmax(-1).gather(-1,k.transpose(1,2))
    pred = val.gather(-1,k.transpose(1,2))
    loss = F.binary_cross_entropy_with_logits(pred,y[...,0].transpose(1,2).float(),reduction="none")
    return (categorical+loss).mean((1,2))


class Policy(p.Request):
    def __init__(self,arm,width=256):
        check(arm in ARMS,"arm")
        super().__init__(width)
        self.arm = arm
        if arm=="partition":
            self.readout[-1] = nn.Linear(width,6)

    def forward(self,tokens,state,patch):
        # Request.forward squeezes only the trailing singleton for repeat.
        raw = super().forward(tokens,state,patch)
        if self.arm=="repeat" or self.training:
            return raw
        return expected_score(raw)


def expected_score(out):
    prob, val = out.float().chunk(2,-1)
    return (prob.softmax(-1)*val.sigmoid()).sum(-1)


def train(arm,tr,va,camera,cfg,device,workers,dest):
    """Mirror policy27.train with the same batches, optimizer, precision and validation rule."""
    p.cache.validate(tr.y)
    check(tr.y.shape==(len(tr),3,8,9),"training layout")
    dest.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(cfg["seed"])
    net = Policy(arm).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.01)
    n = cfg["steps"]
    stream = p.records.StepBatches(len(tr),n,cfg["batch"],cfg["seed"],0,1)
    loader = DataLoader(p.Observations(tr.frames,tr.ids,camera),batch_sampler=stream,
                        num_workers=workers,pin_memory=device.type=="cuda")
    valid = p.Observations(va.frames,va.ids,camera)
    labels = torch.from_numpy(np.ascontiguousarray(tr.y))
    weights = torch.from_numpy(tr.w)
    meta = dict(arm=arm,vision="current",source=cfg,bank=camera.identity,recipe=RECIPES[arm])
    best,history = -1.,[]
    for step,(i,t,e,g) in enumerate(loader,1):
        torch.manual_seed(cfg["seed"]+step)
        net.train()
        factor = min(1.,10*step/n) if step/n<=.1 else .5+.5*math.cos(math.pi*max(0,(step-1)/n-.1)/.9)
        for group in opt.param_groups:
            group["lr"] = cfg["lr"]*factor
        opt.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda",dtype=torch.bfloat16) if (
            device.type=="cuda" and torch.cuda.is_bf16_supported()) else nullcontext()
        with amp:
            out = net(t.to(device),e.to(device),g.to(device))
        loss = (objective(out,labels[i].to(device),arm)*weights[i].to(device)).mean()
        check(torch.isfinite(loss).item(),"nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%cfg["interval"]==0 or step==n:
            z = p.predict(net,valid,device,workers)
            s = float(100*np.average(p.outcome(va.y,z)["S"],weights=va.w))
            history.append(dict(step=step,S=s))
            if s>best:
                best = s
                p.atomic(dest/"best.pt",dict(meta=meta,step=step,net=net.state_dict()))
            print(arm,step,s,flush=True)
    p.atomic(dest/"fit.json",dict(meta=meta,history=history,sha=p.fit26.bank.file_digest(dest/"best.pt")))


def restore(dest,arm,device):
    fit = p.fit26.read(dest/"fit.json")
    ck = dest/"best.pt"
    check(fit["sha"]==p.fit26.bank.file_digest(ck),"weights changed")
    d = torch.load(ck,map_location="cpu",weights_only=True)
    best = max(fit["history"],key=lambda x:x["S"])
    expected = p.fit26.read(ARCHIVE/"value.json")["meta"]
    check(d["meta"]==fit["meta"]==dict(expected,arm=arm,recipe=RECIPES[arm]) and
          d["step"]==best["step"] and fit["history"][-1]["step"]==4096,"training receipt")
    net = Policy(arm)
    net.load_state_dict(d["net"])
    return net.to(device).eval(),fit["sha"],best["S"]


def report(y,logs,routes):
    p.cache.validate(y)
    ci = p.cache.ci_fn(logs)
    raw = {k:p.outcome(y,z) for k,z in routes.items()}
    for k,d in raw.items():
        d.update(F_other_score=d["R"]-d["WS"],fail_score=d["S"]-d["R"],
                 W_loss=d["W"]-d["WS"],F_other_loss=d["F"]-d["W"]-d["R"]+d["WS"],
                 fail_loss=1-d["F"]-d["S"]+d["R"])
    def diff(a,b):
        delta = {k:raw[a][k]-raw[b][k] for k in raw[b]}
        delta.update(changed=routes[a]!=routes[b],gained=delta["S"].clip(min=0),
                     given_back=(-delta["S"]).clip(min=0))
        return ci(delta)
    return dict(frames=len(y),keys_per_request=y.shape[1],logs=len(np.unique(logs)),
                levels={k:ci(d) for k,d in raw.items()},
                share={k:ci({str(j):z==j for j in range(8)}) for k,z in routes.items()},
                paired={a+"-minus-"+b:diff(a,b) for a in ARMS for b in ("value","Dense4096")})


def compare(stage,ds,y,logs,device,workers,dest):
    raw = p.fit26.read(ARCHIVE/(stage+".json"))
    parent = p.Decision(Path(os.environ["OLD"])/"Dense4096",1,device)
    model,signature,_ = p.load_model(Path(os.environ["R27"])/"current/value","value","current",device)
    weights = dict(Dense4096=parent.signature,value=signature)
    check(all(raw["weights"][k]==v for k,v in weights.items()),"baseline receipt")
    routes = dict(Dense4096=p.predict(parent,ds,device,workers),value=p.predict(model,ds,device,workers))
    expected = {k:raw["levels"][k]["S"][0] for k in routes}
    for arm in ARMS:
        model,weights[arm],best = restore(dest/arm,arm,device)
        if stage=="inner":
            expected[arm] = best
        routes[arm] = p.predict(model,ds,device,workers)
    data = report(y,logs,routes)
    for k,v in expected.items():
        np.testing.assert_allclose(data["levels"][k]["S"][0],v,rtol=0,atol=.00005)
    if stage=="panel":
        check(weights==p.fit26.read(dest/"inner.json")["weights"],"inner weights changed")
    data.update(weights=weights,scope=stage+" K1 cached redraw, frame then log; no live scores")
    with (dest/(stage+".json")).open("x") as f:
        json.dump(data,f,allow_nan=False,indent=1)
        f.write("\n")
    print({k:v["S"] for k,v in data["levels"].items()})


def main():
    parser = argparse.ArgumentParser(description="Use round 27 inputs plus R27=old private output and OUT=new private output")
    parser.add_argument("stage",choices=("fit","inner","panel"))
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    check((a.stage=="fit")==bool(a.arm),"fit alone requires --arm")
    os.umask(0o077)
    root = Path(os.environ["OUT"])
    dest = root.resolve()/"reliable28"
    check(root.is_absolute(),"absolute OUT required")
    for path in (ROOT.parents[1],*(Path(os.environ[k]).resolve() for k in
                 ("P1","NEW","OLD","NAV8","FEATURE_LOCAL","R26","R27"))):
        check(path!=dest and path not in dest.parents and dest not in path.parents,"use private OUT")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.stage=="panel":
        src = Path(os.environ["NEW"])
        x,_,_,_,y,g,_ = p.cache.load_panel(src,Path(os.environ["P1"]),None)
        with np.load(src/"pool/D0/scored.npz",allow_pickle=False) as f:
            rows = f["row"][128:]
        frames = p.records.Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
        frames.verify(rows,x)
        ids = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)[rows].astype(str)
        ds = p.Observations(frames,rows,p.visual(rows,ids,True))
        compare(a.stage,ds,y[:,32:],g,device,a.workers,dest)
    else:
        tr,va,rows,tokens,cfg = p.fit26.data("dense")
        cam = p.visual(rows,tokens)
        if a.stage=="fit":
            train(a.arm,tr,va,cam,cfg,device,a.workers,dest/a.arm)
        else:
            compare(a.stage,p.Observations(va.frames,va.ids,cam),va.y,va.logs,device,a.workers,dest)


if __name__=="__main__":
    main()
