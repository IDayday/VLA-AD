"""Bind externally evaluated aliases to source-B decisions and reuse the verified Waymo native evaluator."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from hashlib import file_digest

T=Path(__file__).resolve().parents[2]
W=T/"src/edge_waymo"
R=T/"runtime/edge-evening"
OUT=T/"runtime/edge-waymo/extensions"
FAMILIES={
    "tie-behavior": ("credible-ties","nominees.behavior"), "tie-central": ("credible-ties","nominees.central"),
    "tie-transfer": ("credible-ties","transfer_nomination"), "compact-behavior": ("feasible-imitation","transfer_nomination"),
    "compact-continuation": ("feasible-imitation","nominees.ordinary"), "compact-nominee": ("feasible-imitation","single_nomination"),
    "kinematic-forward": ("physical-proposals","nominees.nonnegative"), "kinematic-signed": ("physical-proposals","nominees.absolute"),
    "kinematic-source-target": ("physical-rescore","nominees.new"), "kinematic-old-target": ("physical-rescore","nominees.absolute"),
    "dense-nominee": ("dense-opportunity","single_nomination"),"dense-tie":("dense-opportunity","nominees.tie")
}
def digest(p):
    with p.open("rb") as h:return file_digest(h,"sha256").hexdigest()
def read(p):return json.loads(p.read_bytes())
def unchanged(p,d):
    if p.is_file():
        if read(p)!=d:raise ValueError(f"Frozen result changed in {p}")
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        name=p.with_suffix(f".{os.getpid()}.tmp");name.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n");name.replace(p)

def bind(name):
    family,field=FAMILIES[name]
    src=T/("runtime/edge-"+family)
    frozen=src/"frozen-policy.json";meta=read(frozen)
    if meta["status"]!="FULL_DESIGN_FROZEN_FOR_CONFIRMATION" or meta["rows"]!=3072:raise ValueError("Expected source-B nomination")
    choice=meta
    for k in field.split("."):choice=choice[k]
    item=src/"policies"/choice/"hug-entry.json";entry=read(item)
    if choice not in meta["formal_arms"] or entry["method"]!=choice:raise ValueError("Inconsistent method identity")
    for key in ("plugin","weights"):
        if digest(Path(entry[key]))!=entry[key+"_sha256"]:raise ValueError("Source nomination changed")
    new=R/"policies"/name/"hug-entry.json";unchanged(new,entry)
    proof=R/"policies"/name/"source-nomination.json"
    unchanged(proof,dict(family=family,field=field,name=choice,decision_sha256=digest(frozen),source_entry=digest(item),external_entry=digest(new)))
    return new,entry

def waymo(name):
    register,entry=bind(name)
    manifest=OUT/"dlc/independent-parity.json";p=read(manifest)
    if p["status"]!="WOD_REPLAY_COMPLETE_BINARY_PARITY" or p["manifest_sha256"]!=digest(OUT/"dlc/features-complete.json"):
        raise ValueError("Native 16-card features have not passed independent parity")
    home=OUT/"heads"/name
    actions=[
        ("freeze.json", ["freeze",name,"--weights",entry["weights"],"--proof",str(register),"--program",entry["plugin"],"--weight-sha",entry["weights_sha256"]]),
        ("dlc/predicted.json", ["infer",name,"--profile","dlc"]),
        ("dlc/accepted.json", ["score",name,"--profile","dlc"])]
    for path,args in actions:
        if not (home/path).exists():subprocess.run(["bash",str(W/"run_extension.sh"),*args],cwd=T,check=True)
    accepted=read(home/"dlc/accepted.json")
    if accepted["status"]!="WOD_EXTENSION_PAIRED_ACCEPTED" or accepted["arm"]!=name or digest(home/"dlc/row-scores.json")!=accepted["row_scores"]["sha256"]:
        raise ValueError("Waymo evaluation incomplete")
    print(name,accepted["results"]["paired"]["rfs_overall"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("operation",choices=("bind","waymo"));p.add_argument("name",choices=FAMILIES)
    a=p.parse_args();(bind if a.operation=="bind" else waymo)(a.name)
