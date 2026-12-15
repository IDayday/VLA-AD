"""Vary only the learned behavior reference for the fixed two-column candidate scorer."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from hug_fixed_readout import GATED, PACKAGE, ROOT as POLICIES, TASK, load_policy
from local_consensus import predict_batch
from transfer_local import SOURCE as LOCAL
from transfer_new import digest, read, unchanged


ROOT = TASK / "runtime/edge-matched-teacher-reference"
ORIGIN = TASK / "runtime/edge-expert-distill"
SHIFT = TASK / "runtime/edge-source-recovery"
REGISTER = TASK / "research/edge-matched-teacher-reference.md"
PANEL = {"design": (6843,22), "confirm": (6895,23)}
MODE = {"hard": "hard-behavior", "pull": GATED}
REFS = ("old", "drivor", "g2")
SEEDS = (271171, 271172, 271173, 271174)
MARGIN = .10


def fit_receipts():
    all_heads = ORIGIN / "trained/complete.json"
    meta = read(all_heads)
    fit = ORIGIN / "capture/targets-verified.json"
    weights = {}
    for family in ("g2-plain", "drivor-plain", "g2-projected", "drivor-projected"):
        for i, seed in enumerate(SEEDS):
            key = f"{family}-{seed}"
            path = ORIGIN / "trained" / key / "weights.pt"
            proof = read(path.with_name("complete.json"))
            expected = {"rows": 5120, "epochs": 12, "initial": 270991 + i%2, "seed": seed,
                        "arm": family, "targets": digest(fit), "registered": meta["registered"],
                        "weights_sha256": meta["weights"][key]}
            if any(proof[k]!=v for k,v in expected.items()) or digest(path)!=expected["weights_sha256"]:
                raise ValueError(f"Incomplete or unmatched teacher distillation {key}")
            weights[key] = expected["weights_sha256"]
    return {"trained": digest(all_heads), "training_targets": digest(fit), "weights": weights,
            "original": digest(LOCAL/"frozen-policy.json"), "bundle": digest(PACKAGE/"policy.json"),
            "registered": digest(REGISTER), "margin": MARGIN}


def bind():
    p = ROOT / "source-freeze.json"
    reference = fit_receipts()
    if p.is_file() and {k:v for k,v in read(p).items() if k!="utc"} != reference:
        raise ValueError("Changed the previously frozen source teacher and scoring rules")
    if not p.is_file():
        unchanged(p, {"utc": datetime.now(timezone.utc).isoformat(), **reference})


class Forward:
    def __init__(self):
        bind()
        self.old = load_policy(POLICIES / "local-nominee/isolated/policy.json")
        frozen = read(ROOT / "source-freeze.json")
        self.refs = {}
        for teacher in REFS[1:]:
            heads = []
            for seed in SEEDS:
                key = f"{teacher}-plain-{seed}"
                p = ORIGIN / "trained" / key / "weights.pt"
                if digest(p)!=frozen["weights"][key]:
                    raise ValueError("The direct reference changed")
                net = self.old.api.core.TrajectoryHead(192)
                net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
                heads.append(net.eval().requires_grad_(False))
            self.refs[teacher] = heads

    @torch.inference_mode()
    def __call__(self, z, q, aux):
        core, engine = self.old.api.core, self.old.model
        observed = engine.observations(z,q,aux)
        p,s = engine.proposals(*observed)
        p,s = p.numpy(),s.sigmoid().numpy()
        drivers = {"old":engine.direct, **self.refs}
        output = {}
        for key,group in drivers.items():
            all_plans = torch.stack([head(*observed) for head in group],1)
            anchor = core.decode(core.encode(all_plans).mean(1)).numpy()
            paths = predict_batch(np.concatenate((p,anchor[:,None]),1),s,list(MODE.values()))
            output[key+"-reference"] = anchor
            output.update({f"{key}-{mode}":paths[arm] for mode,arm in MODE.items()})
        return output


def collect(model, n, get):
    data = {}
    for i in range(0,n,48):
        results = model(*get(slice(i,min(i+48,n))))
        for k,v in results.items():
            data.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in data.items()}


def errors(p, ref):
    d = p-ref
    return np.linalg.norm(d[...,:2],axis=-1).mean(-1), np.abs(np.arctan2(np.sin(d[...,2]),np.cos(d[...,2]))).mean(-1)


def agreement(output, references):
    report = {}
    for key, path in output.items():
        report[key] = {}
        for label, reference in references.items():
            ade, yaw = errors(path, reference)
            report[key][label] = {"ade_m": float(ade.mean()), "mean_yaw_rad": float(yaw.mean())}
    return report


def source_panel(split):
    from capture import arrays, bound_train, past_state, TRAIN

    lock = LOCAL / "frozen-policy.json"
    m, rows, _, basis = bound_train("sft-g2",split,lock if split=="confirm" else None)
    aux = past_state(rows)
    tokens = m.tokens.astype(str)
    gt = np.load(TRAIN/"gt.npy",mmap_mode="r",allow_pickle=False)[rows]
    logs = np.load(TRAIN/"session.npy",mmap_mode="r",allow_pickle=False)[rows].astype(str)
    prior = LOCAL / "evaluations" / split
    registration = read(prior/"exports.json")
    if (len(tokens),len(set(logs)))!=PANEL[split] or registration["source_binding"]!=basis or digest(prior/"tokens.npz")!=registration["panel"]:
        raise ValueError("Changed the original complete B/C source observation roster")
    torch.set_num_threads(6)
    model = Forward()

    def examples(sl):
        q = m.gather(np.arange(sl.start,sl.stop))
        return q["z"],q["query"],torch.from_numpy(aux[sl])

    output = collect(model,len(tokens),examples)
    immutable = {}
    for arm in (*MODE, "reference"):
        label = MODE[arm] if arm in MODE else "drivor-mean"
        alias = registration["aliases"][label]
        p = prior / (alias+".json")
        old = read(p)
        if digest(p)!=registration["files"][alias] or set(old)!=set(tokens.tolist()):
            raise ValueError("Changed originally evaluated deployment")
        data = np.asarray([old[t] for t in tokens],dtype=np.float32)
        drift = float(np.abs(data-output["old-"+arm]).max())
        if drift>1.e-5:
            raise ValueError(f"The standard reference changed materially {arm}, {drift}")
        output["old-"+arm] = data
        immutable[arm] = {"forecast":digest(p),"batch_max_error":drift}
    home = ROOT / "evaluations" / split
    file = home / "tokens.npz"
    arrays(file,tokens=tokens,recordings=logs,recorded=gt)
    raw = home/"reference-trajectories.npz"
    arrays(raw,**{k:v for k,v in output.items() if k.endswith("reference")})
    files = {}
    for key, val in output.items():
        if key.endswith("reference"):
            continue
        f = home / (key+".json")
        unchanged(f,dict(zip(tokens.tolist(),val.tolist(),strict=True)))
        files[key] = digest(f)
    unchanged(home/"exports.json",{"bound":digest(ROOT/"source-freeze.json"),"source_features":basis,"panel":digest(file),"source_file":digest(prior/"exports.json"),
                                  "reference_file":digest(raw),"old_reference_reuse":immutable,"rows":len(tokens),"files":files,"aliases":{k:k for k in files}})


def source_a(small=False):
    home = ORIGIN / "features"
    meta = read(home/"complete.json")
    truth = ORIGIN / "capture/commands.npz"
    if meta["state_sha"]!=digest(home/"state.npz") or read(truth.with_name("complete.json"))["commands"]!=digest(truth) or meta["rows"]!=5120:
        raise ValueError("A exact source reference is not accepted")
    data = {}
    for k in ("z","query"):
        p=home/(k+".npy")
        if not small and digest(p)!=meta["files"][k]:
            raise ValueError("A reference features changed")
        data[k]=np.load(p,mmap_mode="r",allow_pickle=False)
    n=4 if small else 5120
    with np.load(home/"state.npz",allow_pickle=False) as obs,np.load(truth,allow_pickle=False) as labels:
        if not np.array_equal(obs["tokens"],labels["tokens"]):
            raise ValueError("Real teacher output and causal input disagree")
        ref={"recorded":obs["gt"][:n],"native_g2":labels["poses"][:n,0],"native_drivor":labels["poses"][:n,1]}
        aux=obs["aux"][:n]
    torch.set_num_threads(6)
    def examples(sl):
        z, q = (torch.from_numpy(np.array(data[k][sl],copy=True)).view(torch.bfloat16) for k in ("z","query"))
        return z, q, torch.from_numpy(aux[sl])
    output = collect(Forward(),n,examples)
    unchanged(ROOT/("engineering-A.json" if small else "A-fit-agreement.json"),{"rows":n,"source":"training-exposure diagnostic",
              "feature_receipt":digest(home/"complete.json"),"capture":digest(truth.with_name("complete.json")),"agreement":agreement(output,ref)})


def offset(role):
    home=SHIFT/"captures"/role
    p=home/"complete.json"; d=read(p)
    roster=SHIFT/"rosters"/(role+".json")
    n=2048 if role=="fit" else 512
    if d["rows"]!=n or len(set(d["devices"]))!=16 or d["roster"]!=digest(roster):
        raise ValueError("Need the actual time-matched source perturbation states")
    vals={}
    for k in ("z","q","aux","expert","gt"):
        f=home/(k+".npy")
        if digest(f)!=d["files"][k]:
            raise ValueError("Changed native source perturbation states")
        vals[k]=np.load(f,mmap_mode="r",allow_pickle=False)
    torch.set_num_threads(6)
    reports={}
    for i,label in enumerate(("clean","moved")):
        def examples(sl):
            z, q = (torch.from_numpy(np.array(vals[k][sl,i],copy=True)).view(torch.bfloat16) for k in ("z","q"))
            return z, q, torch.from_numpy(np.array(vals["aux"][sl,i],copy=True))
        output=collect(Forward(),n,examples)
        reports[label]=agreement(output,{"native_g2":vals["expert"][:,i],"recorded":vals["gt"][:,i]})
    unchanged(ROOT/("source-offset-"+role+".json"),{"rows":n,"recordings":len({r["recording"] for r in read(roster)}),
            "capture":digest(p),"origin":"same-time independently rendered paired source observations", "agreement":reports})


def score(split,protocol):
    import local_native
    launch=subprocess.run
    def native(args,**kwargs):
        cmd=list(args)
        if Path(cmd[2]).name=="source_sequence_score.py":
            cmd[2:3]=[str(Path(__file__).resolve()),"native-train"]
            cmd[cmd.index("--workers")+1]="24"
        return launch(cmd,**kwargs)
    with patch.object(subprocess,"run",native):
        local_native.ROOT=ROOT
        local_native.panel(split,protocol,False)


def paired(split):
    import pandas as pd

    home=ROOT/"evaluations"/split
    ex=read(home/"exports.json")
    if ex["panel"]!=digest(home/"tokens.npz") or ex["bound"]!=digest(ROOT/"source-freeze.json"):
        raise ValueError("The common source observations or pre-outcome choice changed")
    with np.load(home/"tokens.npz",allow_pickle=False) as f:
        order=np.argsort(f["tokens"]); tokens=f["tokens"][order];gt=f["recorded"][order];labels=f["recordings"][order]
    groups,ix,count=np.unique(labels,return_inverse=True,return_counts=True)
    if (len(tokens),len(groups))!=PANEL[split]:
        raise ValueError("Different full source recording population")
    draws=np.random.default_rng(271271).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    denom=draws@count
    values={}
    for k,h in ex["files"].items():
        p=home/(k+".json")
        if h!=digest(p):raise ValueError("Changed real app commands")
        data=read(p);values[k]=errors(np.asarray([data[t] for t in tokens]),gt)[0]
    def compare(raw,mult):
        out={}
        for mode in MODE:
            for ref in ("drivor","old"):
                x,y=raw["g2-"+mode],raw[ref+"-"+mode]
                delta=mult*(x-y)
                ci=np.quantile(draws@np.bincount(ix,weights=delta)/denom,[.025,.975])
                out[f"{mode}-{ref}"]={"difference":float(delta.mean()),"ci95":ci.tolist()}
        return out
    result={"rows":len(tokens),"recordings":len(groups),"forecasts":digest(home/"exports.json"),
            "recorded_ADE":{"means":{k:float(v.mean()) for k,v in values.items()},"g2_improvement":compare(values,-1)},"native":{}}
    for v in ("v1","v2"):
        dest=home/("native-"+v); r=read(dest/"complete.json"); accepted=read(home/(v+"-verified.json")); raw={}
        if accepted["native"]!=digest(dest/"complete.json") or {k:q["sha256"] for k,q in r["predictions"].items()}!=ex["files"]:
            raise ValueError("Native scores do not bind the exact same policies")
        for arm in ex["files"]:
            p=dest/arm/"per-scene.csv.gz"; f=pd.read_csv(p,dtype={"token":str}).sort_values("token")
            if digest(p)!=r["models"][arm]["files_sha256"][p.name] or not np.array_equal(tokens,f["token"]):
                raise ValueError("The paired native evaluation scene rows changed")
            raw[arm]=100*f["score"].to_numpy()
        result["native"][v]={"receipt":accepted["native"],"means":{k:float(row.mean()) for k,row in raw.items()},
                              "g2_minus":compare(raw,1),"extended_comfort":accepted["extended_comfort"]}
    return result


def decisions(split):
    result=paired(split)
    source=result["recorded_ADE"]["g2_improvement"]
    native=result["native"]
    def preserves(mode):
        return all(r["g2_minus"][f"{mode}-{ref}"]["ci95"][0]>=-MARGIN for r in native.values() for ref in ("old","drivor"))
    if split=="design":
        passable=[m for m in MODE if preserves(m) and source[m+"-drivor"]["difference"]>0]
        nomination=max(passable,key=lambda p:source[p+"-drivor"]["difference"]) if passable else None
        unchanged(ROOT/"frozen-B.json",{"status":"SOURCE_B_GATE_PASSED" if nomination else "SOURCE_B_GATE_STOPPED",
                 "nomination":nomination,"design":result,"registered":digest(ROOT/"source-freeze.json")})
    else:
        a=ROOT/"frozen-B.json"; freeze=read(a); mode=freeze["nomination"]
        passed=mode is not None and preserves(mode) and source[mode+"-drivor"]["ci95"][0]>0
        unchanged(ROOT/"source-accepted.json",{"status":"SOURCE_C_GATE_PASSED" if passed else "STOP_SOURCE_EVIDENCE", "nomination":mode,
                                               "source_B":digest(a),"confirmation":result})


if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=="native-train":
        import source_sequence_score
        del sys.argv[1]
        source_sequence_score.R=ROOT
        source_sequence_score.main()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument("action",choices=("bind","A","offset","export","score","pair"))
        parser.add_argument("--split",choices=("fit","design","confirm"))
        parser.add_argument("--protocol",choices=("v1","v2"))
        parser.add_argument("--smoke",action="store_true")
        a=parser.parse_args()
        if a.action=="bind":bind()
        elif a.action=="A":source_a(a.smoke)
        elif a.action=="offset":offset(a.split)
        elif a.action=="export":source_panel(a.split)
        elif a.action=="score":score(a.split,a.protocol)
        else:decisions(a.split)
