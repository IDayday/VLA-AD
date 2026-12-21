"""Offline 16-way scoring. Use run.sh to set imports; no generation, RL or new labels."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import records
import bank
import expand
import fit24
from heads import check
from learn23 import atomic
from model26 import ARMS, Scorer26
from metrics26 import metrics, summary
from pack26 import VisualCache, manifest_rows

ROOT = Path(__file__).resolve().parent.parent/"noisemap23-scorer-results"
PARENT = {"pilot":"FullParts","dense":"Dense4096"}


def read(path):
    return json.loads(path.read_bytes())


def data(tier):
    """Match the original first-stage scorer. Never mix in the smaller stage-24 corpus."""
    cfg = read(ROOT/PARENT[tier]/"run.json")
    a = argparse.Namespace(**cfg,extra_dir=Path(os.environ["OLD"])/"extra")
    _,tr,va,sig = records.datasets(a)
    check(sig==cfg["sha"] and len(tr)==cfg["train"] and len(va)==cfg["valid"]
          and bank.digest(tr.ids)==cfg["rows"] and not set(tr.logs)&set(va.logs),"split")
    if a.extra:
        receipt = read(ROOT/"extra-verify-26222.json")
        order = expand.layout(Path(os.environ["NEW"]),Path(os.environ["P1"]))[0]
        h = hashlib.sha256()
        for _,i,_ in expand.chunks(order,a.extra):
            h.update(bytes.fromhex(expand.sha(a.extra_dir/f"score-{i}.npz")))
        check(h.hexdigest()==receipt["digest"],"wrong extension labels")
    rows = np.sort(np.concatenate([tr.ids,va.ids]))
    check(len(np.unique(rows))==len(rows),"repeated row")
    # A schema-compatible sparse cache used in 25 can be all zero on other rows.
    sidecar = Path(os.environ["FEATURE_LOCAL"])/"rows.npy"
    if sidecar.exists():
        check(np.isin(rows,np.load(sidecar,allow_pickle=False)).all(),"sparse VLM cache misses rows")
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)[rows].astype(str)
    return tr,va,rows,tokens,cfg


def bind_manifest(dest,rows,tokens):
    if not dest.exists():
        with dest.open("xb") as f:
            np.savez(f,row=rows,token=tokens)
    actual,ids = manifest_rows(dest)
    order = rows.argsort()
    np.testing.assert_array_equal(rows[order],actual)
    np.testing.assert_array_equal(tokens[order],ids)


def token_masks(path,rows,tokens):
    if path is None:
        return None
    ix = rows.argsort()
    rows,tokens = rows[ix],tokens[ix]
    with np.load(path,allow_pickle=False) as m:
        order = np.argsort(m["row"])
        np.testing.assert_array_equal(m["row"][order],rows)
        np.testing.assert_array_equal(m["token"][order].astype(str),tokens)
        valid = m["valid"][order]
    check(valid.shape==(len(rows),2800) and valid.dtype==np.bool_ and valid.any(1).all(),"mask shape")
    return dict(zip(rows,valid))


class Frames26(torch.utils.data.Dataset):
    def __init__(self,rows,cache=None,masks=None):
        self.rows,self.cache,self.masks = rows,cache,masks
        self.logs = rows.logs
        self.data = fit24.PoolRows(rows.frames,rows.ids,rows.logs,rows.p,rows.y,rows.seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,pair):
        i,_ = pair
        row = self.rows.ids[i]
        t,e,p,y,w = self.data[pair]
        check(torch.count_nonzero(t).item()>0,"empty VLM row")
        out = dict(tokens=t,state=e,plans=p,truth=y,weight=w)
        if self.cache is not None:
            patch,pose = self.cache[row]
            out.update(patch=patch,pose=pose)
            if self.masks is not None:
                out["valid"] = self.masks[row]
        return out


def batches(ds,batch,workers):
    for rot in range(3):
        sampler = [(i,rot) for i in range(len(ds))]
        yield from DataLoader(ds,batch_size=batch,sampler=sampler,num_workers=workers)


def inputs(b,arm,device):
    x = {k:v.to(device,non_blocking=True) for k,v in b.items()
         if k in ("tokens","state","plans","patch","pose","valid")}
    return dict(**x,arm=arm)


@torch.no_grad()
def validation(net,arm,ds,device,batch,workers,teacher=False):
    """Lock candidate scores before reading observed outcomes. [rotation,frame,slot]."""
    net.eval()
    probs,qs,ys = [],[],[]
    for b in batches(ds,batch,workers):
        if teacher:
            q,h = fit24.prior(net,*(b[k].to(device) for k in ("tokens","state","plans")))
        else:
            _,q,h = net.choose(**inputs(b,arm,device))
        qs.append(q.cpu().numpy())
        probs.append(h.cpu().numpy())
        ys.append(b["truth"].numpy())
    q,p,y = map(np.concatenate,(qs,probs,ys))
    check(np.isfinite(q).all() and q.shape==(3*len(ds),16),"invalid outputs")
    s = y[np.arange(len(y)),q.argmax(1),0].reshape(3,-1).astype(float)
    value = float(100*np.average(s.mean(0),weights=records.weights(ds.logs)))
    return value,(q,p,y)


def score(raw,reference):
    q,p,y = raw
    np.testing.assert_array_equal(y,reference[2])
    d = metrics(q,p,y,reference[0])
    return {k:v.reshape(3,-1).mean(0,dtype=float) for k,v in d.items()}


def fit(ds,va,dest,meta,device,workers=2,resume=False):
    check(meta["arm"] in ARMS and (meta["arm"]!="sides" or meta["net"]["views"]==6),"arm")
    dest.mkdir(parents=True,exist_ok=resume)
    cfg = meta["cfg"]
    torch.manual_seed(cfg["seed"])
    net = Scorer26(**meta["net"]).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.01)
    start,best,history = 0,None,[]
    if resume:
        ck = torch.load(dest/"last.pt",weights_only=True,map_location="cpu")
        check(ck["meta"]==meta,"resume configuration")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start,best,history = ck["step"],ck["best"],ck["history"]
    n = cfg["steps"]
    stream = records.StepBatches(len(ds),n,cfg["batch"],cfg["seed"],0,1,start)
    loader = DataLoader(ds,batch_sampler=stream,num_workers=workers,pin_memory=device.type=="cuda")
    total,count = 0.,0
    for step,b in enumerate(loader,start+1):
        torch.manual_seed(cfg["seed"]+step)
        net.train()
        warm = min(.1,max(0.,1.-1/n))
        t = step/n
        factor = t/warm if t<=warm else .5+.5*math.cos(math.pi*max(0,(step-1)/n-warm)/(1-warm))
        for group in opt.param_groups:
            group["lr"] = cfg["lr"]*factor
        opt.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda",dtype=torch.bfloat16) if (
            device.type=="cuda" and torch.cuda.is_bf16_supported()) else nullcontext()
        with amp:
            logits = net(**inputs(b,meta["arm"],device))
            labels = b["truth"][...,1:7].to(device).clamp(0,1)
            terms = F.binary_cross_entropy_with_logits(logits,labels,reduction="none").mean((1,2))
            loss = (terms*b["weight"].to(device)).mean()
        check(torch.isfinite(loss).item(),"nonfinite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        total,count = total+loss.detach(),count+1
        if step%cfg["interval"] and step!=n:
            continue
        s,_ = validation(net,meta["arm"],va,device,cfg["eval_batch"],workers)
        history.append(dict(step=step,S=s,loss=total.item()/count))
        if best is None or s>best["S"]:
            best = dict(S=s,step=step)
            atomic(dest/"best.pt",dict(meta=meta,best=best,net=net.state_dict()))
        doc = dict(meta=meta,step=step,best=best,history=history,complete=step==n)
        atomic(dest/"last.pt",dict(**doc,net=net.state_dict(),opt=opt.state_dict()))
        atomic(dest/"fit.json",doc)
        print(history[-1],flush=True)
        total,count = 0.,0


def restore(path,meta,device):
    receipt = read(path/"fit.json")
    state = torch.load(path/"best.pt",weights_only=True,map_location="cpu")
    check(receipt["complete"] and receipt["meta"]==state["meta"]==meta
          and receipt["best"]==state["best"],"incompatible checkpoint")
    net = Scorer26(**meta["net"])
    net.load_state_dict(state["net"])
    return net.to(device).eval(),state["best"]


def aggregate(blocks,logs):
    avg = {}
    for name,d in blocks.items():
        avg[name] = {k:np.mean([v[k] for v in d],axis=0) for k in d[0]}
    comparisons = [(k,"parent") for k in avg if k!="parent"] + [
        ("vlm","state"),("current","vlm"),("history","current"),("history","vlm"),
        ("history","visual"),("visual","state"),("sides","history")]
    return dict(levels={k:summary(d,logs) for k,d in avg.items()},
                deltas={a+"_minus_"+b:summary(avg[a],logs,avg[b]) for a,b in comparisons
                        if a in avg and b in avg})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["manifest","audit","fit","compare"])
    parser.add_argument("--tier",choices=PARENT,default="pilot")
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--seed",type=int,choices=[19,37,71],default=19)
    parser.add_argument("--all-seeds",action="store_true")
    parser.add_argument("--with-sides",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--mask",type=Path)
    a = parser.parse_args()
    check(a.workers>=0 and (a.stage=="fit" or not a.resume)
          and (a.stage=="compare" or not (a.with_sides or a.all_seeds)),"arguments")
    dest = Path(os.environ["OUT"])/a.tier
    dest.mkdir(exist_ok=True,parents=True)
    manifest = dest/"manifest.npz"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr,va,rows,tokens,cfg = data(a.tier)
    bind_manifest(manifest,rows,tokens)
    if a.stage=="manifest":
        print(dict(rows=len(rows),train=len(tr),valid=len(va)))
        return
    if a.stage in ("audit","compare"):
        name = PARENT[a.tier]
        ref,sha = fit24.frozen(name,device)
        s,raw = validation(ref,None,Frames26(va),device,cfg["eval_batch"],a.workers,teacher=True)
        target = read(ROOT/name/"fit.json")["best"]["pool"]["S"]
        np.testing.assert_allclose(s,target,atol=1e-4,rtol=0)
        baselines = score(raw,raw)
        if a.stage=="audit":
            report = dict(reference=name,checkpoint=sha,frames=len(va),logs=len(np.unique(va.logs)),
                          levels=summary(baselines,va.logs))
            atomic(dest/"parent.json",report)
            print({k:report["levels"][k] for k in ("S","random_S","oracle_S","pair_TTC_gate","pair_DAC_nc")})
            return
        del ref
    cache = VisualCache(dest/"vision",manifest)
    masks = token_masks(a.mask,rows,tokens)
    train,valid = Frames26(tr,cache,masks),Frames26(va,cache,masks)
    def metadata(arm,seed):
        return dict(arm=arm,net=dict(channels=cache.channels,views=cache.views,width=cfg["width"]),
                    cfg={k:cfg[k] for k in ("steps","lr","batch","eval_batch","interval")}|dict(seed=seed),
                    tier=a.tier,visual=cache.identity,mask=bank.file_digest(a.mask) if a.mask else None,
                    source=bank.file_digest(Path(__file__).with_name("model26.py")),
                    trainer=bank.file_digest(Path(__file__)),
                    rows=bank.digest(tr.ids),tokens=bank.digest(tokens),plans=bank.digest(tr.p),
                    scores=bank.digest(tr.y),valid=bank.digest(va.ids),valid_labels=bank.digest(va.y))
    def folder(arm,seed):
        return dest/f"{arm}-{seed}"
    if a.stage=="fit":
        check(a.arm is not None,"--arm")
        fit(train,valid,folder(a.arm,a.seed),metadata(a.arm,a.seed),device,a.workers,a.resume)
        return
    arms = list(ARMS) if a.with_sides else [arm for arm in ARMS if arm!="sides"]
    seeds = [19,37,71] if a.all_seeds else [a.seed]
    blocks,locked,by_seed = {"parent":[baselines]}, {}, {}
    for arm in arms:
        blocks[arm] = []
        for seed in seeds:
            path = folder(arm,seed)
            net,best = restore(path,metadata(arm,seed),device)
            value,results = validation(net,arm,valid,device,cfg["eval_batch"],a.workers)
            np.testing.assert_allclose(value,best["S"],atol=1e-4,rtol=0)
            blocks[arm].append(score(results,raw))
            locked[path.name] = bank.file_digest(path/"best.pt")
            by_seed[path.name] = value
            del net
    doc = aggregate(blocks,va.logs)
    doc.update(tier=a.tier,parent=name,reference_sha=sha,locked=locked,by_seed=by_seed,
               seeds=seeds,frames=len(va),logs=len(np.unique(va.logs)),visual=cache.identity)
    out = dest/("inner-all.json" if a.all_seeds else f"inner-{a.seed}.json")
    atomic(out,doc)
    print({arm:levels["S"] for arm,levels in doc["levels"].items()})


if __name__=="__main__":
    main()
