"""Release preparation and full native comparison with the same human references for A and B."""

import argparse
import builtins
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from anchor_explore import OLD,TASK,read,unchanged,validated_score
from bc_expand import bind
import navhard_a_search as old
from human_anchor_assets import load_B
from human_same_anchor_actor import ADDITIONAL,EPS,INITIAL,RULES,HumanAnchor,load_policy

ROOT=OLD/"human-same-anchor-ab"
ACTOR=Path(__file__).with_name("human_same_anchor_actor.py")
LOADER=Path(__file__).with_name("human_anchor_assets.py")
PLAN=TASK/"research/edge-ab-human-shared-anchor.md"
LOCK=ROOT/"frozen.json"
NUMERIC=ROOT/"numeric-assets.json"
ORIGINAL=TASK/"runtime/edge-external/proposal-ensemble/policies/proposal-ensemble-se2-mean/policy.json"
HISTORY=TASK/"delivery/edge-g2-ab-closed/evidence-with-navhard-exact-waymo.json"
MEMBERS=("271011","271012","271071","271072","271073","271074")


def prepare():
    b=read(ORIGINAL)
    frozen=TASK/b["freeze"]
    if b["freeze_sha256"]!=bind(frozen)["sha256"] or b["mode"]!="proposal-ensemble-se2-mean":
        raise ValueError("Expected the actually delivered and verified six-head B")
    manifest=read(frozen)
    anchor=read(TASK/manifest["reference"]["checkpoint"])
    base_policy=TASK/anchor["programs"]["base-policy"]["path"]
    historical=read(base_policy)
    first=historical["weights"]["six-components"]
    p=base_policy.parent/first["path"]
    released={MEMBERS[0]:bind(p)}
    if released[MEMBERS[0]]["sha256"]!=first["sha256"]:
        raise ValueError("The fixed first generation weights differ from released B")
    for s in MEMBERS[1:]:
        weights=manifest["generators"][s]["scorer"]
        released[s]=bind(TASK/weights["path"])
        if released[s]["sha256"]!=weights["weights"]:
            raise ValueError("Changed originally deployed combined generator/scorer")
    programs={
        "ensemble-backend":bind(TASK/"src/edge_external/proposal_ensemble_actor.py"),
        "causal-input-validation":anchor["programs"]["base-predict"],
        "geometry-core":anchor["programs"]["core"],
        "physical-readout":anchor["programs"]["readout"],
    }
    numeric={"programs":programs,"seeds":list(map(int,MEMBERS)),"released_B_rule":manifest["rule"],
             "six_geometry_and_score_weights":released,"human_reference_weights":anchor["reference_weights"],
             "human_reference_weights_only":True,"no_legacy_configuration_or_score_receipts_for_inference":True}
    unchanged(NUMERIC,numeric)
    authority={"plan":bind(PLAN),"numeric_only":bind(NUMERIC),"A_actor":bind(ACTOR),"shared_loader":bind(LOADER),
               "delivered_original_B":bind(ORIGINAL),"original_reference_link":bind(TASK/manifest["reference"]["checkpoint"]),
               "B_previous_exact_native":bind(HISTORY),"locked_first_grid":list(INITIAL),"locked_only_if_needed":list(ADDITIONAL),
               "no_other_reference_training_source_at_execution":True}
    unchanged(LOCK,authority)
    for name,rule in RULES.items():
        unchanged(ROOT/"policies"/(name+".json"),{"frozen":bind(LOCK),"actor":name,"rule":rule})
    return authority


def blocked_open(forbidden):
    original_builtin=builtins.open
    original_path=Path.open
    def check(value):
        if isinstance(value,(str,bytes,Path)):
            location=Path(value.decode() if isinstance(value,bytes) else value).resolve()
            if location in forbidden:
                raise PermissionError("Legacy DrivoR or evaluation manifest denied by engineering test")
        return value
    return (patch.object(builtins,"open",lambda value,*a,**k:original_builtin(check(value),*a,**k)),
            patch.object(Path,"open",lambda value,*a,**k:original_path(check(value),*a,**k)))


def smoke():
    study=prepare()
    torch.set_num_threads(1)
    olddoc=read(ORIGINAL)
    family=read(TASK/olddoc["freeze"])
    anchor=read(TASK/family["reference"]["checkpoint"])
    base=TASK/anchor["programs"]["base-policy"]["path"]
    blacklist={ORIGINAL.resolve(),(TASK/olddoc["freeze"]).resolve(),(TASK/family["reference"]["checkpoint"]).resolve(),base.resolve(),HISTORY.resolve()}
    blacklist.update((base.parent/x["path"]).resolve() for n,x in read(base)["weights"].items() if n.startswith("drivor-"))
    blacklist.update((TASK/x).resolve() for x in family["dependencies"] if x.endswith(".json") and x not in
                     {i["path"] for i in read(NUMERIC)["programs"].values()})
    fixture=TASK/"delivery/edge-g2-94-92/example-features.npz"
    with np.load(fixture,allow_pickle=False) as z:
        data=[torch.from_numpy(z[k]) for k in ("z","query","aux")]
        order=z["tokens"].tolist()
    history=read(HISTORY)["roles"]["B"]
    nav=read(TASK/history["NAVTEST"]["prediction"]["path"])
    receipt=read(TASK/history["WOD"]["receipt"]["path"])
    physical=read(TASK/receipt["predictions"]["path"])
    map_by_case=read(TASK/physical["paired_feature_manifest"]["path"])["frames"]
    visual={}
    for token in sorted(physical["trajectories"])[::61][:8]:
        with np.load(TASK/map_by_case[token]["feature"]["path"],allow_pickle=False) as f:
            visual[token]=tuple(torch.from_numpy(f[k])[None] for k in ("z","query","aux"))
    logs=[]; scope,data_only=blocked_open(blacklist)
    with scope,data_only,torch.inference_mode():
        model=HumanAnchor(study)
        released=load_B(study["numeric_only"])
        for index,t in enumerate(order):
            sample=tuple(k[index:index+1] for k in data)
            existing=released(*sample).numpy()[0]
            p,_=model(*sample,INITIAL,audit=True)
            if not np.array_equal(existing.view(np.uint32),np.asarray(nav[t],np.float32).view(np.uint32)):
                raise ValueError("Score-independent numeric loader changed the actual B NAVTEST command")
            if len(p)!=9 or any(not np.isfinite(m).all() for m in p.values()):
                raise ValueError("One of the new A rules lost an actual observation")
            logs.append(t)
        for t,inputs in visual.items():
            if not np.array_equal(released(*inputs).numpy()[0].view(np.uint32),
                                  np.asarray(physical["trajectories"][t],np.float32).view(np.uint32)):
                raise ValueError("Shared three human BC asset loader changed the signed B Waymo output")
    unchanged(ROOT/"engineering.json",{"registration":bind(LOCK),"numeric_assets":bind(NUMERIC),
              "legacy_DrivoR_parameters_and_evaluation_manifests_denied":len(blacklist),
              "B_same_historical_actual_output_bitwise":{"NAVTEST":len(logs),"Waymo":len(visual)},
              "A_options_actual_inputs":len(logs),"fixed_human_BC_identical_to_B":True})
    print(len(logs),len(visual),len(blacklist),flush=True)


@torch.inference_mode()
def inference(work):
    split,rows,keys=work
    torch.set_num_threads(1)
    m,_,aux=old.inputs(split)
    actor=HumanAnchor(read(LOCK))
    p=np.empty((len(rows),len(keys),8,3),np.float32)
    s=np.zeros((len(rows),len(EPS),6),bool)
    for start in range(0,len(rows),24):
        idx=rows[start:start+24]
        x=m.gather(idx)
        h=torch.from_numpy(np.array(aux[idx],copy=True))
        for k in range(len(idx)):
            plans,statistics=actor(x["z"][k:k+1],x["query"][k:k+1],h[k:k+1],keys=keys,audit=True)
            p[start+k]=np.stack([plans[n][0] for n in keys])
            s[start+k]=np.stack([statistics[n][0] for n in EPS])
    return rows,p,s


def export(split,phase):
    study=prepare()
    if phase=="extra" and read(ROOT/"v1-accepted.json")["eligible"]:
        raise ValueError("Additional coefficient only activates when the initial grid cannot meet 94")
    names=INITIAL if phase=="initial" else ADDITIONAL
    m,tokens,_=old.inputs(split)
    ids=np.argsort(m.coordinates[:,0],kind="stable")
    coords=[(split,x,names) for x in np.array_split(ids,10)]
    output=np.empty((len(tokens),len(names),8,3),np.float32)
    audit=np.zeros((len(tokens),len(EPS),6),bool)
    with ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context("spawn")) as pool:
        for ix,series,selected in pool.map(inference,coords):
            output[ix]=series
            audit[ix]=selected
    arch=ROOT/phase/split
    arch.mkdir(parents=True,exist_ok=True)
    candidates={}
    for i,n in enumerate(names):
        local=output[:,i]
        if not np.isfinite(local).all():
            raise ValueError("Incomplete actual spectrum output")
        file=arch/(n+".json")
        unchanged(file,dict(zip(tokens.tolist(),local.tolist(),strict=True)))
        candidates[n]=bind(file)
    changed={e:{"members":audit[:,i].sum(0).tolist(),"scenes":int(audit[:,i].any(1).sum())} for i,e in enumerate(EPS)}
    unchanged(arch/"exports.json",{"study":study["numeric_only"],"rows":len(tokens),"forecasts":candidates,
                   "nonhighest_v1_slots_due_to_same_human_reference":changed,"real_causal_plan":m.plan_sha,"draft_v1_only_generation":True})


def score(split,phase):
    f=ROOT/phase/split
    stage=read(f/"exports.json")
    proto="v1" if split=="TEST" else "navhard"
    output=f/proto
    if output.exists():
        return
    if split=="NAVHARD":
        v1=read(ROOT/("v1-accepted.json" if phase=="initial" else "extra-v1-accepted.json"))
        names=v1["eligible"]
    else:
        names=tuple(stage["forecasts"])
    if not names:
        unchanged(f/"no-qualified-A.json",{"spectrum":bind(f/"exports.json"),"evaluated":0})
        return
    with TemporaryDirectory(dir=f) as temp:
        stage_dir=Path(temp)/"native"
        args=[sys.executable,"-Bu","src/score_policies.py","--split",split,"--protocol",proto,"--workers","17",
              "--verify-scenes","16","--output",str(stage_dir)]
        for name in names:
            p=stage["forecasts"][name]
            if bind(TASK/p["path"])!=p:
                raise ValueError("Modified NAVSIM physical forecasts after register")
            args+=["--predictions",f"{name}={TASK/p['path']}"]
        subprocess.run(args,cwd=TASK,check=True)
        stage_dir.rename(output)


def shortlist(phase):
    a=ROOT/phase/"TEST"
    forecasts=read(a/"exports.json")
    docs=a/"v1/complete.json"
    values={k:validated_score(docs,k,v["sha256"],"v1") for k,v in forecasts["forecasts"].items()}
    eligible=sorted([k for k,v in values.items() if v["value"]>=94],key=lambda k:values[k]["value"],reverse=True)
    release=ROOT/("v1-accepted.json" if phase=="initial" else "extra-v1-accepted.json")
    unchanged(release,{"native":bind(docs),"tested":values,"eligible":eligible,"one_shared_BC_source":bind(NUMERIC),
                      "first_nomination_solely_by_complete_native_v1":eligible[0] if eligible else None,
                      "actual_slot_use":forecasts["nonhighest_v1_slots_due_to_same_human_reference"]})
    print({k:r["value"] for k,r in values.items()},eligible,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","smoke","export","score","shortlist"))
    p.add_argument("--split",choices=("TEST","NAVHARD"))
    p.add_argument("--phase",choices=("initial","extra"),default="initial")
    a=p.parse_args()
    if a.action in ("prepare","smoke"):
        (prepare if a.action=="prepare" else smoke)()
    elif a.action=="shortlist":
        shortlist(a.phase)
    else:
        (export if a.action=="export" else score)(a.split,a.phase)
