"""Exact dev-cache evaluation. New arms only after inner screening. Not live replay."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from eval23 import base, rebuild, Frames
from fit26 import (ROOT, bind_manifest, read, bank, check, fit24, atomic, VisualCache,
                   inputs, restore, metrics, summary, token_masks)
from model26 import ARMS
from heads import combine


@torch.no_grad()
def panel(frames,rows,plans,net,device,arm=None,cache=None,masks=None):
    net.eval()
    scores,parts = [],[]
    for first in range(0,len(rows),8):
        ids = rows[first:first+8]
        t,e = [torch.stack(a).repeat_interleave(2,0) for a in zip(*(frames(i) for i in ids))]
        p = torch.tensor(plans[first:first+8].reshape(-1,16,8,3),dtype=torch.float32)
        if arm is None:
            logits = net.score(net.encode(t.to(device),e.to(device)),p.to(device))
            h = logits.float().sigmoid()[...,1:]
            q = combine(h)
        else:
            x,u = [torch.from_numpy(np.stack(a)).repeat_interleave(2,0)
                   for a in zip(*(cache[i] for i in ids))]
            obs = dict(tokens=t,state=e,plans=p,patch=x,pose=u)
            if masks is not None:
                obs["valid"] = torch.from_numpy(np.stack([masks[i] for i in ids])).repeat_interleave(2,0)
            _,q,h = net.choose(**inputs(obs,arm,device))
        scores.append(q.cpu().numpy())
        parts.append(h.cpu().numpy())
    return np.concatenate(scores),np.concatenate(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm",choices=ARMS,help="omit for the published parent audit")
    parser.add_argument("--mask",type=Path,help="dev mask only if the training run used verified masks")
    parser.add_argument("--explore-seed19",action="store_true",
                        help="locked single-seed development check only; no deployment decision")
    a = parser.parse_args()
    if a.explore_seed19:
        check(a.arm in ("current","history"),"only the two predeclared arms")
    a.z, a.p1, old, out = [Path(os.environ[k]) for k in ("Z","P1","OLD","OUT")]
    rows, prior, _, _ = rebuild.previous(a)
    folder = old/"recovery/rebuilt"
    plans, values = rebuild.read_pool(folder,rows,prior)
    ref = read(ROOT.parent/"noisemap25-decision-results"/"components.json")
    check(bank.digest(plans)==ref["locked_sha256"]["pool"],"wrong development pool")
    logs,split = base.design(a.p1)
    logs = logs[rows]
    check(len(rows)==256 and len(np.unique(logs))==13 and (split[rows]==1).all(),"held rows")
    frames = Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
    tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)[rows].astype(str)
    if not a.arm:
        bind_manifest(out/"dev.npz",rows,tokens)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent,sig = fit24.frozen("Dense4096",device)
    q,p = panel(frames,rows,plans,parent,device)
    check(sig==ref["weights"]["pool"] and bank.digest(q)==ref["locked_sha256"]["Q"]
          and bank.digest(p[...,:5])==ref["locked_sha256"]["factors"],"reproduce 25 first")
    attempts,locked = {},{}
    if a.arm:
        src = out/"dense"
        receipt = read(src/("inner-19.json" if a.explore_seed19 else "inner-all.json"))
        if a.explore_seed19:
            for key in ("current","history"):
                arm = receipt["levels"][key]
                check(arm["delta"][0]>0 and arm["rescue_delta"][0]>0 and
                      arm["severe"][0]<receipt["levels"]["parent"]["severe"][0],"single-seed screen")
        check(receipt["seeds"]==([19] if a.explore_seed19 else [19,37,71]) and receipt["parent"]=="Dense4096","lock inner first")
        manifest = out/"dev.npz"
        check(manifest.is_file(),"run parent audit first")
        bind_manifest(manifest,rows,tokens)
        cache = VisualCache(out/"dev-vision",manifest)
        masks = token_masks(a.mask,rows,tokens)
        train = read(src/"vision"/"COMPLETE.json")
        check(VisualCache(src/"vision",src/"manifest.npz").identity==receipt["visual"],"training bank")
        dev = read(out/"dev-vision"/"COMPLETE.json")
        for key in ("backend","model","format","channels","dtype"):
            check(dev["shards"][0][key]==train["shards"][0][key],"vision "+key)
        for seed in receipt["seeds"]:
            path = src/f"{a.arm}-{seed}"
            digest = bank.file_digest(path/"best.pt")
            check(digest==receipt["locked"][path.name],"changed checkpoint")
            m = read(path/"fit.json")["meta"]
            check(m["arm"]==a.arm and m["cfg"]["seed"]==seed and m["visual"]==receipt["visual"]
                  and m["net"]["views"]==cache.views and (m["mask"] is None)==(masks is None)
                  and m["source"]==bank.file_digest(Path(__file__).with_name("model26.py")),
                  "view, mask or network mismatch")
            net,_ = restore(path,m,device)
            attempts[path.name] = panel(frames,rows,plans,net,device,a.arm,cache,masks)
            locked[path.name] = digest
    # Labels are loaded only after the scores are fixed.
    with np.load(folder/"labels.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["row"],rows)
        y = f["y"]
    check(bank.digest(y)==ref["labels_sha256"],"label identity")
    base.validate(y)
    rebuild.match(plans,values,prior,y)
    y = y.reshape(-1,16,9)
    def stats(b,h):
        v = metrics(b,h,y,q)
        return {k:x.reshape(len(rows),2).mean(1) for k,x in v.items()}
    base_raw = stats(q,p)
    parent_scores = summary(base_raw,logs)
    np.testing.assert_allclose(parent_scores["S"],ref["metrics"]["S"],atol=2e-5,rtol=0)
    doc = dict(parent=parent_scores, weights=locked, parent_sha=sig,scope="development cache only")
    if attempts:
        raw = {k:stats(*v) for k,v in attempts.items()}
        avg = {k:np.mean([r[k] for r in raw.values()],axis=0) for k in base_raw}
        doc.update(arm=a.arm,levels=summary(avg,logs),delta=summary(avg,logs,base_raw),
                   per_seed={k:summary(d,logs)["S"] for k,d in raw.items()},visual=cache.identity)
    if a.explore_seed19:
        doc.update(scope="exploratory seed 19 only, development cache",seeds=[19])
        target = out/("dev-exploratory-"+a.arm+".json")
        check(not target.exists(),"already evaluated")
    else:
        target = out/("dev-"+(a.arm or "parent")+".json")
    atomic(target,doc)
    print((doc.get("levels") or doc["parent"])["S"])


if __name__=="__main__":
    main()
