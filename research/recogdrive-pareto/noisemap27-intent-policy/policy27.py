"""Single-request supervised policies. D0 and the scene encoders stay frozen."""
import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import fit26
import records
from heads import check
from learn23 import atomic
from teacher27 import cache
from eval23 import Decision

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "noisemap23-scorer-results/Dense4096"
CAM = ROOT / "noisemap26-visual-results"
ARMS = ("value", "winner", "regret")


def objective(logits, scores, arm):
    """[B,8] action logits and [B,3,8] training PDMS in [0,1]. No per-row rescaling."""
    logits, scores = logits.float(), scores.detach().float()
    check(scores.shape == (len(logits),3,8) and logits.shape == (len(scores),8), "training shape")
    m = scores.mean(1)
    if arm == "value":
        return F.binary_cross_entropy_with_logits(logits, m, reduction="none").mean(-1)
    if arm == "winner":
        peak = scores.amax(1)
        wins = (peak == peak.amax(-1, keepdim=True)).float()
        return -(F.log_softmax(logits, -1) * wins).sum(-1) / wins.sum(-1)
    check(arm == "regret", "unknown objective")
    # Stable -log(1-p_i), even for a confident but wrong classification.
    ban = torch.eye(8, device=logits.device, dtype=torch.bool)
    others = logits[:, None, :].masked_fill(ban, -torch.inf).logsumexp(-1)
    return ((m.amax(-1, keepdim=True) - m) * F.softplus(logits - others)).sum(-1)


class Request(nn.Module):
    """Never reads any predicted trajectory, candidate metadata or score."""
    def __init__(self, width=256):
        super().__init__()
        d = width
        self.query = nn.Parameter(torch.randn(8,d)*.02)
        self.state = nn.Sequential(nn.Linear(24,d), nn.LayerNorm(d))
        self.semantic = nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,d))
        self.vision = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,d))
        self.xy = nn.Parameter(torch.randn(60,d)*.02)
        self.text = nn.TransformerDecoderLayer(d,4,4*d,batch_first=True,norm_first=True,activation="gelu")
        self.front = nn.TransformerDecoderLayer(d,4,4*d,batch_first=True,norm_first=True,activation="gelu")
        self.readout = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))

    def forward(self, tokens, state, patch):
        check(state.shape == (len(tokens),24) and patch.shape == (len(tokens),6,10,1024), "observation")
        q = self.query + self.state(state.float())[:,None]
        q = self.text(q, self.semantic(tokens.float()))
        q = self.front(q, self.vision(patch.float().flatten(1,2))+self.xy)
        return self.readout(q).squeeze(-1).float()


class Observations(torch.utils.data.Dataset):
    def __init__(self, frames, ids, camera=None):
        self.frames, self.ids, self.camera = frames, ids, camera

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i = index[0] if isinstance(index,tuple) else index
        row = self.ids[i]
        t,e = self.frames(row)
        check(torch.count_nonzero(t).item()>0,"empty VLM row")
        patch = self.camera[row][0][3] if self.camera else np.zeros((6,10,1024),dtype=np.float16)
        return i,t,e,patch


def visual(rows, tokens, dev=False):
    root = Path(os.environ["R26"])
    manifest = root / ("dev.npz" if dev else "dense/manifest.npz")
    check(manifest.is_file(),"missing R26 manifest")
    fit26.bind_manifest(manifest,rows,tokens)
    bank = fit26.VisualCache(root/("dev-vision" if dev else "dense/vision"),manifest)
    receipt = fit26.read(CAM/("dev-camera.json" if dev else "dense/camera.json"))
    check(bank.identity == receipt["identity"] and bank.views==6 and bank.channels==1024, "vision identity")
    return bank


@torch.no_grad()
def predict(model, ds, device, workers):
    logits = []
    for _,t,e,p in DataLoader(ds,batch_size=16,shuffle=False,num_workers=workers):
        if isinstance(model,Decision):
            out = model.bind(t,e).v
        else:
            out = model.eval()(t.to(device),e.to(device),p.to(device))
        check(out.shape==(len(t),8) and torch.isfinite(out).all().item(),"nonfinite policy")
        logits.append(out.cpu().numpy())
    return np.concatenate(logits).argmax(1)


def outcome(y,z):
    check(y.ndim==4 and y.shape[2:]==(8,9) and z.shape==(len(y),)
          and np.isin(z,np.arange(8)).all(), "K1 redraw")
    row = y[np.arange(len(y)),:,z]
    d = cache.metrics(row, z[:,None])
    s = d["S"]
    d.update(zero=s==0, low60=s<.60, S90=s>=.90,
             severe=(s<.60)&(y[...,0].max(2)>=.90))
    return {k:v.mean(1,dtype=float) for k,v in d.items()}


def result(y, logs, routes):
    # Keys are repetitions of one decode. No key or label is involved in choosing z.
    cache.validate(y)
    ci = cache.ci_fn(logs)
    raw = {a:outcome(y,z) for a,z in routes.items()}
    def contrast(a,b):
        s = raw[a]["S"]-raw[b]["S"]
        d = {k:raw[a][k]-raw[b][k] for k in raw[b]}
        d.update(gained=s.clip(min=0),given_back=(-s).clip(min=0),changed=routes[a]!=routes[b])
        return ci(d)
    return dict(frames=len(y),keys_per_request=y.shape[1],logs=len(np.unique(logs)),
                levels={a:ci(v) for a,v in raw.items()},
                share={a:ci({str(k):z==k for k in range(8)}) for a,z in routes.items()},
                vs_Dense4096={a:contrast(a,"Dense4096") for a in ARMS},
                regret_vs_value=contrast("regret","value"),regret_vs_winner=contrast("regret","winner"))


def train(a, tr, va, camera, cfg, device, dest):
    dest.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(cfg["seed"])
    net = Request().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.01)
    n = cfg["steps"]
    stream = records.StepBatches(len(tr),n,cfg["batch"],cfg["seed"],0,1)
    loader = DataLoader(Observations(tr.frames,tr.ids,camera),batch_sampler=stream,
                        num_workers=a.workers,pin_memory=device.type=="cuda")
    valid = Observations(va.frames,va.ids,camera)
    cache.validate(tr.y)
    scores = torch.tensor(tr.y[...,0],dtype=torch.float32)
    weights = torch.from_numpy(tr.w)
    best,history = -1.,[]
    meta = dict(arm=a.arm,vision=a.vision,source=cfg,bank=camera.identity if camera else None)
    for step,(i,t,e,p) in enumerate(loader,1):
        torch.manual_seed(cfg["seed"]+step)
        net.train()
        lr = min(1.,10*step/n) if step/n<=.1 else .5+.5*math.cos(math.pi*max(0,(step-1)/n-.1)/.9)
        for group in opt.param_groups:
            group["lr"] = cfg["lr"]*lr
        opt.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda",dtype=torch.bfloat16) if (
            device.type=="cuda" and torch.cuda.is_bf16_supported()) else nullcontext()
        with amp:
            out = net(t.to(device),e.to(device),p.to(device))
        loss = (objective(out,scores[i].to(device),a.arm)*weights[i].to(device)).mean()
        check(torch.isfinite(loss).item(),"loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%cfg["interval"]==0 or step==n:
            z = predict(net,valid,device,a.workers)
            s = float(100*np.average(outcome(va.y,z)["S"],weights=va.w))
            history.append(dict(step=step,S=s))
            if s>best:
                best = s
                atomic(dest/"best.pt",dict(meta=meta,step=step,net=net.state_dict()))
            print(step,s,flush=True)
    atomic(dest/"fit.json",dict(meta=meta,history=history,sha=fit26.bank.file_digest(dest/"best.pt")))


def load_model(dest,arm,vision,device):
    fit = fit26.read(dest/"fit.json")
    ck = dest/"best.pt"
    check(fit["sha"]==fit26.bank.file_digest(ck),"changed checkpoint")
    d = torch.load(ck,map_location="cpu",weights_only=True)
    best = max(fit["history"],key=lambda u:u["S"])
    meta = d["meta"]
    expected = fit26.read(CAM/"dense/camera.json")["identity"] if vision=="current" else None
    check(meta==fit["meta"] and meta["source"]==fit26.read(REF/"run.json")
          and meta["bank"]==expected and meta["arm"]==arm and meta["vision"]==vision
          and d["step"]==best["step"] and fit["history"][-1]["step"]==4096, "training receipt")
    net = Request()
    net.load_state_dict(d["net"])
    return net.to(device).eval(),fit["sha"],best["S"]


def compare(a, ds, y, logs, device, dest):
    archive = fit26.read(REF/"cache.json")
    parent = Decision(Path(os.environ["OLD"])/"Dense4096",1,device)
    check(parent.signature==archive["locked_weights"]["Dense4096"][0],"wrong Dense V")
    routes = dict(Dense4096=predict(parent,ds,device,a.workers))
    locked = dict(Dense4096=parent.signature)
    is_dev = a.stage=="panel"
    expect = {"Dense4096":archive["one"]["levels"]["Dense4096"]["S"][0] if is_dev
              else fit26.read(REF/"fit.json")["best"]["one"]["S"]}
    inner = fit26.read(dest/"inner.json") if is_dev else None
    for arm in ARMS:
        net,locked[arm],expected = load_model(dest/arm,arm,a.vision,device)
        if is_dev:
            check(inner["weights"][arm]==locked[arm],"inner model changed")
        else:
            expect[arm] = expected
        routes[arm] = predict(net,ds,device,a.workers)
    report = result(y,logs,routes)
    for k,v in expect.items():
        np.testing.assert_allclose(report["levels"][k]["S"][0],v,atol=.00005,rtol=0)
    report.update(weights=locked, vision=a.vision, scope=a.stage+" fixed K=1 replay, log-balanced")
    with (dest/(a.stage+".json")).open("x") as f:
        import json
        json.dump(report,f,indent=1,allow_nan=False)
        f.write("\n")
    print({k:v["S"] for k,v in report["levels"].items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["fit","inner","panel"])
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--vision",choices=["current","vlm"],default="current")
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    check((a.stage=="fit")==bool(a.arm),"only fit takes --arm")
    dest = Path(os.environ["OUT"])/a.vision
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.stage=="panel":
        src = Path(os.environ["NEW"])
        x,_,_,_,y,g,_ = cache.load_panel(src,Path(os.environ["P1"]),None)
        with np.load(src/"pool/D0/scored.npz",allow_pickle=False) as f:
            rows = f["row"][128:]
        frames = records.Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
        frames.verify(rows,x)
        ids = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)[rows].astype(str)
        cam = visual(rows,ids,True) if a.vision=="current" else None
        compare(a,Observations(frames,rows,cam),y[:,32:],g,device,dest)
    else:
        tr,va,rows,tokens,cfg = fit26.data("dense")
        cam = visual(rows,tokens) if a.vision=="current" else None
        if a.stage=="fit":
            train(a,tr,va,cam,cfg,device,dest/a.arm)
        else:
            compare(a,Observations(va.frames,va.ids,cam),va.y,va.logs,device,dest)


if __name__ == "__main__":
    main()
