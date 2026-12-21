"""Matched inner analysis: fixed rotations, then logs. No development-panel input."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import evaluate24
import fit24
from heads import check
from judge25 import ARMS, ROOT, Judge, matched, reference, adapter
from eval23 import cache
from scorer24 import prior

BASE = "Dense4096"
ARMS5 = ("flat", *ARMS)


def signed(q, p, y):
    """All results per pool, including gross gains if only good switches were kept."""
    check(q.shape==p.shape==y.shape[:2] and q.shape[1]==16 and y.shape[-1]==9
          and np.isfinite(q).all() and np.isfinite(p).all(), "scores")
    j, old = q.argmax(1), p.argmax(1)
    i = np.arange(len(j))
    chosen, initial = y[i,j], y[i,old]
    s, b = chosen[:,0].astype(float), initial[:,0].astype(float)
    f = chosen[:,7].astype(float)
    w = f*(chosen[:,8]==j//2)
    gap = y[...,0].max(1)-s
    gate = chosen[:,1]*chosen[:,2]
    supply = y[...,0].max(1)>=.9
    rescue = supply & (initial[:,0]<.60)
    mid = supply & ~rescue & (initial[:,0]<.90)
    return dict(S=s, F=f, W=w, WS=w*s, W90=w*(chosen[:,0]>=.9),
                changed=(j!=old).astype(float), changed_request=(j//2!=old//2).astype(float),
                gained=np.maximum(0,s-b), given_back=np.maximum(0,b-s), joint_oracle=np.maximum(s,b),
                rescue_share=rescue.astype(float), rescue_delta=(s-b)*rescue,
                mid_delta=(s-b)*mid, rest_delta=(s-b)*~(rescue|mid),
                rescue_to90=(rescue & (chosen[:,0]>=.9)).astype(float),
                new_collapse=(supply & (initial[:,0]>=.60) & (chosen[:,0]<.60)).astype(float),
                regret=gap, large_loss=gap*(gap>=.30), bias=q[i,j]-s,
                gate_loss=1-gate, ttc_loss=5/12*gate*(1-chosen[:,4]),
                progress_loss=5/12*gate*(1-chosen[:,3]), comfort_loss=2/12*gate*(1-chosen[:,5]))


def contrast(cells):
    """Both main effects at each level and the interaction. Units are points."""
    def diff(a,b):
        return {k:a[k]-b[k] for k in a}
    ans = {a+"_minus_base":diff(cells[a],cells[BASE]) for a in ARMS5}
    for a,b in (("direct","flat"), ("both","utility"), ("utility","flat"),
                ("both","direct"), ("blind","direct"), ("both","flat")):
        ans[a+"_minus_"+b] = diff(cells[a],cells[b])
    ans["interaction"] = diff(ans["both_minus_direct"],ans["utility_minus_flat"])
    return ans


def report(blocks, logs):
    ci = cache.ci_fn(np.asarray(logs))
    def summarize(rows):
        return {arm:ci(data) for arm,data in rows.items()}
    avg = {a:{k:np.mean([b[a][k] for b in blocks.values()],axis=0)
              for k in next(iter(blocks.values()))[a]} for a in (BASE,*ARMS5)}
    levels = summarize(avg)
    effects = summarize(contrast(avg))
    step0 = {}
    for arm in ARMS5:
        m = effects[arm+"_minus_base"]
        step0[arm] = arm if m["S"][0]>0 and all(m[k][0]>=v for k,v in
                       (("F",-1),("W",-1),("WS",-.5))) else BASE
    return dict(per_seed={k:summarize(b) for k,b in blocks.items()},
                levels=levels, paired=effects, inner_point_screen=step0,
                note="Screen only. F/W/WS vs Dense4096 means, not the final paired D0 lower limits. "
                     "Three rotations within row, seeds averaged before bootstrapping logs. "
                     "Joint oracle selects only between this scorer and Dense4096.")


@torch.no_grad()
def predict(teacher, judges, va, device, batch):
    obs = {k:[] for k in (BASE,*judges)}
    for rot in range(3):
        batches = DataLoader(va,batch_size=batch,sampler=[(i,rot) for i in range(len(va))])
        part = {k:[] for k in obs}
        for b in batches:
            t,e,p,y,_ = fit24.prepare(b,device)
            q,h = prior(teacher,t,e,p)
            scores = {BASE:q}
            for name,net in judges.items():
                scores[name] = net(t,e,p,q,h)["score"]
            truth,old = y.cpu().numpy(),q.cpu().numpy()
            for k,score in scores.items():
                part[k].append(signed(score.cpu().numpy(),old,truth))
        for k,rows in part.items():
            obs[k].append({m:np.concatenate([v[m] for v in rows]) for m in rows[0]})
    return {k:{m:np.mean([v[m] for v in rotations],axis=0,dtype=float) for m in rotations[0]}
            for k,rotations in obs.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    a = parser.parse_args()
    root = Path(os.environ["OUT"])
    stage = "inner-full" if a.full else "inner-pilot"
    dest = root/(stage+".json")
    check(not dest.exists(), "existing analysis")
    cfg = fit24.parse([str(root),"--tier","dense","--arm","direct"])
    _,va = matched(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher,sig = fit24.frozen(BASE,device)
    archive = json.loads((ROOT/"runs.json").read_bytes())["fits"]
    blocks, locked = {}, {}
    for seed in ((19,37,71) if a.full else (19,)):
        tag = reference(seed)
        judges, targets = {}, {}
        meta = json.loads((ROOT/tag/"fit.json").read_bytes())["meta"]
        check(meta["teacher"]==sig, "parent")
        for arm in ARMS5:
            path = Path(os.environ["R24"])/tag if arm=="flat" else root/f"J{seed}_{arm}"
            digest = evaluate24.fingerprint(path)
            if arm=="flat":
                check(digest==archive[tag]["weights"]["best"], "changed reference")
            fit = json.loads((path/"fit.json").read_bytes())
            ck = torch.load(path/"best.pt",weights_only=True,map_location="cpu")
            check(fit["complete"] and fit["meta"]==ck["meta"]==dict(meta,arm=arm)
                  and ck["step"]==fit["best"]["step"], "unmatched training run")
            net = Judge(arm,width=meta["width"])
            net.load_state_dict(ck["model"])
            judges[arm] = net.to(device).eval()
            locked[path.name] = dict(best=digest, step=ck["step"])
            targets[arm] = fit["best"]["S"]
            targets[BASE] = fit["history"][0]["val"]["base_S"]
        block = predict(teacher, judges, va, device, cfg.eval_batch)
        for arm, vals in block.items():
            np.testing.assert_allclose(100*np.mean(vals["S"]*va.w),targets[arm],rtol=0,atol=1e-4)
        blocks[str(seed)] = block
    doc = report(blocks,va.logs)
    doc.update(locked=locked,parent=sig,frames=len(va),logs=len(np.unique(va.logs)))
    fit24.atomic(dest,doc)
    print({k:v["S"] for k,v in doc["levels"].items()})


if __name__=="__main__":
    with adapter():
        main()
