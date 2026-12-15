"""Assemble the approved side-camera extension from immutable TRAIN observations."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np

from credit_inertia import publish, read
from credit_inertia_agentinput_export import load_arrays, pack
from policy_credit_panel import BASE as ORIGINAL, PANEL, SPEC
from residual_panel import ROOT, sha


OUT = ROOT / "cache/side-camera-full-v1"
PLAN = OUT / "population.json"
STUDY = ROOT / "notes/side-camera-expansion.md"
STUDY_SHA = "ddefb364fb3593494f7cf67a905154aa5103a508fc1cb3c670277a1664067f9e"
GATE = OUT / "GATE.json"
FIT = ROOT / "runs/side-camera-full-v1"
OBS = OUT / "TRAIN"
NEW = OUT / "new-observations"
SPLITS = {"TUNE-confirmation": ("TUNE", 15859), "TEST": ("TEST", 12146), "NAVHARD": ("NAVHARD", 5912)}
SIZE = 46705
WIDTH = 4096
WAVES = (SIZE + WIDTH - 1) // WIDTH


def admit():
    if identity := read(GATE):
        if (identity["status"],identity["decision"],identity["study_sha256"])!=("PASS","EXPAND",STUDY_SHA):
            raise ValueError("The original native development report did not admit expansion")
    else:
        raise ValueError("Missing real native development decision")


def registration():
    if sha(STUDY)!=STUDY_SHA:
        raise ValueError("Expanded camera experiment changed")
    source=ROOT/"cache/vlm-manifests/TRAIN.json"
    role_file=ROOT/"cache/opportunity/pilot-panel.json"
    role={r["source"]:r["part"] for r in read(role_file)["rows"]}
    population=read(source)["rows"]
    fitted=[r for r in population if role[r["session"]]=="fit"]
    old=read(PANEL)
    old_map={r["token"]:i for i,r in enumerate(old["rows"])}
    held=[r for r in old["rows"] if r["part"]!="fit"]
    fit=[r["token"] for r in fitted]
    tokens=fit+[r["token"] for r in held]
    missing=[k for k in fit if k not in old_map]
    if (len(fitted),len({r["session"] for r in fitted}),len(held),len(tokens),len(set(tokens)),len(missing))!=(
            63089,96,6144,69233,69233,SIZE):
        raise ValueError("Expected all and only new fit requests in the same 96 source recordings")
    old_fitted={r["token"] for r in old["rows"] if r["part"]=="fit"}
    if set(fit).intersection(old_map)!=old_fitted or {r["part"] for r in held}!={"val","hold"} or (
            sum(r["part"]=="val" for r in held),sum(r["part"]=="hold" for r in held))!=(2048,4096):
        raise ValueError("Original fitted subset or original validation/holdouts changed")
    if set(r["session"] for r in held)&{r["session"] for r in fitted}:
        raise ValueError("Fitting recordings overlap held recordings")
    spec=read(SPEC)
    model=next(row for row in spec["policies"] if row["name"]=="spatial_vlm-projected-ensemble")
    if model!=old["model"] or sha(SPEC)!=old["frozen_specs"]:
        raise ValueError("Candidate extraction changed the frozen front-view spatial ensemble")
    result={"status":"PASS","fit":fit,"val":[r["token"] for r in held if r["part"]=="val"],
            "hold":[r["token"] for r in held if r["part"]=="hold"],"tokens":tokens,"missing":missing,
            "original_rows":[old_map.get(t,-1) for t in tokens],
            "model":model,"training_manifest_sha256":sha(source),"prior_panel_sha256":sha(PANEL),
            "recordings_sha256":sha(role_file),"policy_specs_sha256":sha(SPEC),"study_sha256":STUDY_SHA}
    publish(PLAN,result)
    return result


def rank_observe(rank):
    import policy_credit_features as existing

    admit()
    data=read(PLAN)
    # Adapt the existing observation-only extractor in this isolated process.
    # No original source file or original archive is written.
    existing.PANEL=PLAN
    existing.memberships=lambda split: data["missing"]
    existing.rank_work(SimpleNamespace(split="TRAIN",rank=rank,out=NEW,world=16,fixture=False))


def launch_observations():
    admit()
    data=read(PLAN)
    NEW.mkdir(parents=True,exist_ok=True)
    slots=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(slots)!=16 or len(set(slots))!=16:
        raise ValueError("Expanded extraction needs actual assigned 16 GPUs")
    began=monotonic()
    jobs=[]
    for rank,slot in enumerate(slots):
        log=(NEW/f"worker-{rank:02d}.log").open("w")
        job=subprocess.Popen([sys.executable,"-B","-u",__file__,"observe","--rank",str(rank)],
                             stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"CUDA_VISIBLE_DEVICES":slot})
        jobs.append((job,log))
    failed=[]
    for rank,(proc,log) in enumerate(jobs):
        code=proc.wait()
        log.close()
        if code:
            failed.append(rank)
    if failed:
        raise RuntimeError(f"Expanded causal readout racks failed: {failed}")
    parts=[]
    for rank,indices in enumerate(np.array_split(np.arange(SIZE),16)):
        at=NEW/f"rank-{rank:02d}"
        proof=read(at/"PASS.json")
        found=load_arrays(at/"menu.npz")
        if (proof["status"]!="PASS" or proof["identity"]["panel"]!=sha(PLAN)
                or proof["menu_sha256"]!=sha(at/"menu.npz") or not np.array_equal(found["indices"],indices)
                or found["token"].tolist()!=[data["missing"][k] for k in indices]):
            raise ValueError(f"Unexpected new causal proposal identities on rank {rank}")
        parts.append(found)
    menus={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    pack(NEW/"menu.npz",**menus)
    publish(NEW/"PASS.json",{"status":"PASS","plan_sha256":sha(PLAN),"menu_sha256":sha(NEW/"menu.npz"),
                            "world":16,"rows":SIZE,"reads_outcomes":False,"seconds":monotonic()-began})
    assemble_observations()


def assemble_observations():
    data=read(PLAN)
    if read(NEW/"PASS.json")["menu_sha256"]!=sha(NEW/"menu.npz"):
        raise ValueError("New action menu was changed")
    old=ORIGINAL/"TRAIN"
    if read(old/"PASS.json")["menu_sha256"]!=sha(old/"menu.npz"):
        raise ValueError("Original action menu was changed")
    sources=[load_arrays(s/"menu.npz") for s in (old,NEW)]
    token=np.r_[sources[0]["token"],sources[1]["token"]]
    index={s:i for i,s in enumerate(token)}
    order=np.array([index[t] for t in data["tokens"]])
    if len(index)!=len(token) or len(order)!=len(token):
        raise ValueError("Expanded observation descriptors do not exactly cover the frozen cohort")
    menu={k:np.concatenate([s[k] for s in sources])[order] for k in ("token","ids","base","chosen")}
    if menu["ids"].shape!=(69233,64) or not np.array_equal(menu["ids"][np.arange(len(order)),menu["base"].argmax(1)],
                                                          menu["chosen"]):
        raise ValueError("Reused and new front-view baseline decisions lost parity")
    OBS.mkdir(parents=True,exist_ok=True)
    pack(OBS/"menu.npz",**menu)
    publish(OBS/"PASS.json",{"status":"PASS","contains_outcomes":False,"observations":len(order),
                             "plan_sha256":sha(PLAN),"menu_sha256":sha(OBS/"menu.npz"),
                             "original_source":sha(old/"PASS.json"),"new_source":sha(NEW/"PASS.json")})


class ExpandedObserved:
    """Load the old/new original deterministic feature shards without copying either source."""

    def __init__(self,folder,device):
        import torch
        from policy_credit_train import motion_features

        if folder!=OBS:
            raise ValueError("Expected the registered expanded original TRAIN observations")
        proof=read(folder/"PASS.json")
        if proof["menu_sha256"]!=sha(folder/"menu.npz") or proof["plan_sha256"]!=sha(PLAN):
            raise ValueError("Expanded observation manifest was changed")
        m=load_arrays(folder/"menu.npz")
        self.tokens=m["token"]
        self.ids=torch.as_tensor(m["ids"].astype(np.int64),device=device)
        self.base=torch.as_tensor(m["base"],device=device)
        self.motion=torch.as_tensor(motion_features(),device=device)
        self.feature=torch.empty((len(self.tokens),64,588),dtype=torch.float16,device=device)
        pos={t:i for i,t in enumerate(self.tokens)}
        found=set()
        for src in (ORIGINAL/"TRAIN",NEW):
            for rank in range(16):
                folder=src/f"rank-{rank:02d}"
                menu=folder/"menu.npz"
                rc=read(folder/"PASS.json")
                if rc["menu_sha256"]!=sha(menu):
                    raise ValueError("Changed original or new immutable proposal identity")
                q=load_arrays(menu)
                ix=np.array([pos[t] for t in q["token"]])
                features=np.load(folder/"features.npy",mmap_mode="r")
                if features.shape!=(len(ix),64,588) or set(ix).intersection(found) or not np.array_equal(m["ids"][ix],q["ids"]):
                    raise ValueError("Missing or reordered frozen candidate features")
                found.update(ix.tolist())
                for start in range(0,len(ix),384):
                    part=slice(start,start+384)
                    self.feature[torch.as_tensor(ix[part],device=device)]=torch.as_tensor(
                        np.array(features[part]),device=device)
        if len(found)!=len(self.tokens):
            raise ValueError("Incomplete fitted and held observation feature coverage")
        self.proof=sha(OBS/"PASS.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","observe"))
    p.add_argument("--rank",type=int)
    a=p.parse_args()
    if a.phase=="register":
        registration()
    elif a.rank is None:
        launch_observations()
    else:
        rank_observe(a.rank)
