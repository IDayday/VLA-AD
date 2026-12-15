"""Reuse the locked geometry trigger and compare two unchanged whole plans."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import local_locomotion as physical
from transfer_new import digest, read, unchanged


TASK = physical.TASK
ROOT = TASK / "runtime/edge-local-forward-replacement"
REGISTER = TASK / "research/edge-local-forward-replacement.md"
NEW = ("whole-drivor", "forward-candidate")
TRAIN = TASK / "runtime/corpus-raw/TRAIN"
HUG = TASK / "runtime/edge-evening/hug-control-diagnostic/late-reversal/probe/accepted-reversal-diagnostic.json"


def bind():
    p = ROOT / "freeze.json"
    data = {"registration": digest(REGISTER), "code": digest(Path(__file__)), "original": digest(physical.ROOT / "freeze.json"),
            "source_controls": digest(physical.ROOT / "paired.json"), "diagnostic": digest(HUG),
            "deploy": digest(TASK / "delivery/edge-g2-94-92/predict.py")}
    if not p.is_file():
        unchanged(p, {**data, "locked_utc": datetime.now(timezone.utc).isoformat()})
    if {k:v for k,v in read(p).items() if k!="locked_utc"} != data:
        raise ValueError("Changed forward whole-plan study")
    return digest(p)


def choice(proposals, scores, direct):
    utility = scores.mean(-1)
    winner = utility.argmax(1)
    rows = np.arange(len(proposals))
    keep = (scores[rows,winner][:,None] - scores).max(-1) <= .008 + 1e-8
    forward, _ = physical.chords(proposals.reshape(-1,8,3))
    keep &= ((forward>=physical.BACKWARD).all(1) & (forward.sum(1)>physical.FORWARD_SUM)).reshape(keep.shape)
    delta = proposals - direct[:,None]
    yaw = delta[...,2]
    distance = np.linalg.norm(delta[...,:2],axis=-1).mean(-1)+1.5*np.abs(np.arctan2(np.sin(yaw),np.cos(yaw))).mean(-1)
    slot = np.where(keep,distance+1e-7*(1-utility),np.inf).argmin(1)
    found = keep.any(1)
    return np.where(found[:,None,None],proposals[rows,slot],direct), keep.sum(1)


def select(split, roster):
    from capture import bound_train, past_state
    from hug_fixed_readout import ROOT as POLICIES, load_policy

    lock = physical.BASE / "frozen-policy.json" if split == "confirm" else None
    m, index, _, signature = bound_train("sft-g2",split,lock)
    rows = {t:i for i,t in enumerate(m.tokens.astype(str))}
    indices = np.asarray([rows[t] for t in roster], dtype=int)
    aux = past_state(index[indices]); torch.set_num_threads(6)
    actor = load_policy(POLICIES / "local-nominee/isolated/policy.json")
    chunks = []
    with torch.inference_mode():
        for start in range(0,len(indices),48):
            sub = slice(start,start+48)
            d = m.gather(indices[sub]); obs = actor.model.observations(d["z"],d["query"],torch.from_numpy(aux[sub]))
            p, logits = actor.model.proposals(*obs)
            h = torch.stack([model(*obs) for model in actor.model.direct],axis=1)
            direct = actor.api.core.decode(actor.api.core.encode(h).mean(1)).numpy()
            c, n = choice(p.numpy(),logits.sigmoid().numpy(),direct)
            chunks.append((c,n,direct))
    return (*map(np.concatenate,zip(*chunks,strict=True)), signature)


def recorded(tokens):
    ids = np.load(TRAIN/"token.npy",mmap_mode="r",allow_pickle=False).astype(str)
    rows = {t:i for i,t in enumerate(ids)}
    idx = np.array([rows[t] for t in tokens],dtype=int)
    gt = np.load(TRAIN/"gt.npy",mmap_mode="r",allow_pickle=False)[idx]
    if gt.shape != (len(tokens),8,3) or not np.isfinite(gt).all():
        raise ValueError("Frozen recorded poses absent")
    fore,_ = physical.chords(gt)
    back = fore<physical.BACKWARD
    return gt, (back[:,:-1]&back[:,1:]).any(1), (fore.sum(1)>physical.FORWARD_SUM)&~back.any(1)


def audit_a():
    lock = bind(); parts=[]
    for i in range(physical.PARTS):
        p=physical.ROOT/"A"/f"part-{i}.npz"
        if read(p.with_suffix(".json"))["payload"]!=digest(p):
            raise ValueError("Original source A routing audit mismatch")
        with np.load(p,allow_pickle=False) as x:
            parts.append((x["tokens"],x["enabled"],x["reference"]))
    tokens,gate,saved = map(np.concatenate,zip(*parts,strict=True))
    gt, reverse, forward = recorded(tokens)
    candidate, found, direct, feature = select("fit",tokens[gate])
    if not np.allclose(physical.chords(direct)[0],saved[gate],rtol=0.,atol=5.e-5):
        raise ValueError("Changed source A independent forward reference")
    y=gt[gate,:,:2]; ade=lambda x: np.linalg.norm(x[...,:2]-y,axis=-1).mean(1)
    unchanged(ROOT/"source-A.json",{"lock":lock,"features":feature,"rows":len(tokens),"triggered":int(gate.sum()),
              "recorded_reverse":int(reverse.sum()),"reverse_triggered":int((reverse&gate).sum()),"forward_triggered":int((forward&gate).sum()),
              "forward_candidate_available":int((found>0).sum()),"whole_drivor_trigger_ADE_m":float(ade(direct).mean()),
              "forward_candidate_trigger_ADE_m":float(ade(candidate).mean())})


def export(split, small=False):
    lock = bind()
    tokens,rec,_,prior,(base,direct)=physical.cohort(split)
    gate=physical.triggers(base,direct)[-1]
    if small:
        subset=np.r_[np.flatnonzero(gate)[:4],np.flatnonzero(~gate)[:4]]
        tokens,rec,base,direct,gate=(v[subset] for v in (tokens,rec,base,direct,gate))
    gt, reverse, forward = recorded(tokens)
    c,n,d,features=select(split,tokens[gate]); d0=direct[gate]
    if not np.allclose(d,d0,rtol=0.,atol=5.e-5):
        raise ValueError("Frozen native independent DrivoR reference changed")
    fore=physical.chords(c)[0]
    if (fore<physical.BACKWARD).any() or (fore.sum(1)<=physical.FORWARD_SUM).any():
        raise ValueError("Selected command violates physical forward conditions")
    from capture import arrays
    home=ROOT/("engineering" if small else "evaluations")/split
    panel=home/"tokens.npz"; arrays(panel,tokens=tokens,recordings=rec)
    files={}; geometry={}
    y=gt[gate,:,:2]; ade=lambda x: np.linalg.norm(x[...,:2]-y,axis=-1).mean(1)
    for k,p in zip(NEW,(d0,np.where((n>0)[:,None,None],c,d0)),strict=True):
        full=base.copy(); full[gate]=p
        if not np.array_equal(full[~gate].view(np.uint32),base[~gate].view(np.uint32)):
            raise ValueError("A bypassed action was changed")
        reverse_changed=int(np.any(full[reverse].view(np.uint32)!=base[reverse].view(np.uint32),axis=(1,2)).sum())
        improvement=ade(base[gate])-ade(p)
        geometry[k]={"recorded_reverse_changed":reverse_changed,"recorded_forward_ade_gain_m":float(improvement[forward[gate]].mean()),
                     "all_triggered_ade_gain_m":float(improvement.mean())}
        f=home/(k+".json"); unchanged(f,dict(zip(tokens.tolist(),full.tolist(),strict=True))); files[k]=digest(f)
    unchanged(home/"exports.json",{"lock":lock,"rows":len(tokens),"source":prior,"features":features,"panel":digest(panel),
              "files":files,"aliases":{k:k for k in NEW},"geometry":geometry,"triggered":int(gate.sum()),
              "recorded_reverse":int(reverse.sum()),"recorded_forward_triggered":int((forward&gate).sum()),
              "forward_candidate_available":int((n>0).sum())})


def native(split, protocol):
    import local_native
    local_native.ROOT=ROOT
    launch=subprocess.run
    def use_workers(argv,**options):
        args=list(argv)
        if Path(args[2]).name=="source_sequence_score.py":
            args[args.index("--workers")+1]="12"
        return launch(args,**options)
    with patch.object(subprocess,"run",use_workers):
        local_native.panel(split,protocol,False)


def summarize(split):
    import pandas as pd
    lock=bind(); home=ROOT/"evaluations"/split; ex=read(home/"exports.json")
    with np.load(home/"tokens.npz",allow_pickle=False) as z:
        order=np.argsort(z["tokens"]); tokens=z["tokens"][order]; sessions=z["recordings"][order]
    if (len(tokens),len(set(sessions)))!=physical.SIZES[split] or ex["panel"]!=digest(home/"tokens.npz"):
        raise ValueError("Original full source coverage changed")
    comparison=physical.ROOT/"evaluations"/split
    groups, inverse, sizes=np.unique(sessions,return_inverse=True,return_counts=True)
    draws=np.random.default_rng(271252).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    results={}
    for protocol in ("v1","v2"):
        values={}; proofs={}; history=set()
        for parent,arms in ((home,NEW),(comparison,physical.ARMS)):
            root=parent/("native-"+protocol); n=read(root/"complete.json"); v=read(parent/(protocol+"-verified.json")); history.add(v["extended_comfort"])
            files=read(parent/"exports.json")["files"]
            if v["native"]!=digest(root/"complete.json") or {k:p["sha256"] for k,p in n["predictions"].items()}!=files:
                raise ValueError("Native whole-plan control predictions or proof changed")
            proofs[str(parent.name)+str(parent.parent.parent.name)]=v["native"]
            for arm in arms:
                path=root/arm/"per-scene.csv.gz"; score=pd.read_csv(path,dtype={"token":str}).sort_values("token")
                if digest(path)!=n["models"][arm]["files_sha256"][path.name] or not np.array_equal(score["token"],tokens):
                    raise ValueError("Native scenarios differ across arms")
                values[arm]=100*score["score"].to_numpy()
        if len(history)!=1:
            raise ValueError("EC coverage changed between whole and reconstructed commands")
        pairs={}
        for a in NEW:
            for b in physical.ARMS:
                d=values[a]-values[b]; bootstrap=draws@np.bincount(inverse,weights=d)/(draws@sizes)
                pairs[a+" minus "+b]={"difference":float(d.mean()),"ci95":np.quantile(bootstrap,[.025,.975]).tolist()}
        results[protocol]={"means":{a:float(v.mean()) for a,v in values.items()},"matched":pairs,"native":proofs,"valid_ec":history.pop()}
    eligible=[a for a,g in ex["geometry"].items() if g["recorded_reverse_changed"]==0 and g["recorded_forward_ade_gain_m"]>=.10
              and all(v["matched"][a+" minus base"]["ci95"][0]>=-physical.MARGIN for v in results.values())]
    if split=="design":
        designated=max(eligible,key=lambda a:(ex["geometry"][a]["recorded_forward_ade_gain_m"],a==NEW[0]),default=None)
        status="B_FROZEN" if designated else "B_STOPPED"
    else:
        designated=read(ROOT/"design.json")["arm"]
        status="C_CONFIRMED" if designated in eligible else "C_STOPPED"
    unchanged(ROOT/(split+".json"),{"freeze":lock,"status":status,"arm":designated,"eligible":eligible,"results":results,
              "coverage":{k:v for k,v in ex.items() if k in ("rows","geometry","triggered","recorded_reverse","recorded_forward_triggered","forward_candidate_available")}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("bind","A","export","native","pair")); parser.add_argument("--split",choices=("design","confirm"))
    parser.add_argument("--protocol",choices=("v1","v2")); parser.add_argument("--smoke",action="store_true"); args=parser.parse_args()
    if args.action=="export": export(args.split,args.smoke)
    elif args.action=="native": native(args.split,args.protocol)
    elif args.action=="pair": summarize(args.split)
    else: {"bind":bind,"A":audit_a}[args.action]()
