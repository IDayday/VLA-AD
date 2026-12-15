"""Freeze the primary continuous head and its budget-matched comparator from complete development replays."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import tempfile

import torch
from score_pack import digest

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"weights/frozen-primary-v1"
SCENES=17475

def read(path):
    return json.loads(path.read_text())

def candidates(family):
    base=ROOT/"results"/family["scores"]
    summary=read(base/"summary.json");inputs={};scorecards={}
    for v in ("v1","v2"):
        path=base/v/"complete.json";info=read(path)
        if info["scenes"]!=SCENES or info["split"]!="TUNE" or info["protocol"]!=v:raise ValueError(f"Wrong evaluation cohort {path}")
        if info["models"]!=summary[v]:raise ValueError("Native score summary disagrees with source")
        inputs[str(path.relative_to(ROOT))]=digest(path)
    for group in family["candidates"]+family["controls"]:
        seeds=[]
        for i in range(1,family["seeds"]+1):
            name=f"{group}-s{i}";root=ROOT/"runs"/family["campaign"]/name
            design=read(root/"complete.json");path=root/"weights.pt"
            if design["status"]!="complete" or name!=design["config"]["name"]:raise ValueError(f"Mismatched training record {root}")
            expected=design.get("weights_sha256",design.get("checkpoint_sha256"))
            if expected is None:expected=read(root/"history.json")[-1]["weights_sha256"]
            if expected!=digest(path):raise ValueError(f"Changed trained weights in {root}")
            seeds.append(dict(seed=i,name=name,init=design["config"].get("init"),v1=summary["v1"][name]["value"],
                              v2=summary["v2"][name]["value"],weights=str(path),sha256=expected,training_sha256=digest(root/"complete.json")))
        representative=sorted(seeds,key=lambda s:(-s["v2"],-s["v1"],s["seed"]))[0]
        scorecards[group]=dict(group=group,campaign=family["campaign"],mean_v1=mean(s["v1"] for s in seeds),mean_v2=mean(s["v2"] for s in seeds),
                               point=representative["seed"],seeds=seeds)
    return scorecards,inputs

def ordering(g):
    return (-g["mean_v2"],-g["mean_v1"],g["campaign"],g["group"])

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--check-family",type=int);a=parser.parse_args()
    config=read(ROOT/"config/final-families.json")
    if a.check_family is not None:
        f=config["families"][a.check_family];cards,inputs=candidates(f)
        print(sorted(cards.values(),key=ordering)[0]["group"],len(inputs));return
    if DEST.exists():
        r=read(DEST/"selection.json")
        if r["contract_sha256"]!=digest(ROOT/"config/final-families.json") or any(digest(Path(m["checkpoint"]))!=m["sha256"] for m in read(DEST/"models.json")):raise ValueError("Existing freeze changed")
        print("Verified prior final selection.");return
    records=[];options=[];receipts={}
    for f in config["families"]:
        cards,inputs=candidates(f);receipts.update(inputs);records.extend(cards.values())
        ctrl=sorted((cards[n] for n in f["controls"]),key=ordering)[0]
        options.extend((cards[n],ctrl) for n in f["candidates"])
    primary,control=sorted(options,key=lambda item:ordering(item[0]))[0]
    DEST.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix=".freeze-",dir=DEST.parent))
    models=[]
    def stage(name,source,sha,role,seed,group):
        path=Path(source);checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        spec=checkpoint["spec"]
        if checkpoint["architecture"]!="continuous_actor" or spec["input_width"]!=1536 or spec["ego_only"]:raise ValueError(f"Wrong deployment policy: {name}")
        out=temporary/(name+".pt");shutil.copyfile(path,out)
        if digest(out)!=sha:raise ValueError(f"Copy mismatch: {name}")
        models.append(dict(name=name,checkpoint=str(DEST/out.name),sha256=sha,original=str(path),role=role,seed=seed,group=group,spec=spec))
    for role,family in (("primary",primary),("matched-control",control)):
        for s in family["seeds"]:stage(f'{role}-s{s["seed"]}',s["weights"],s["sha256"],role,s["seed"],family["group"])
    for i,entry in enumerate(config["additional_baselines"]):
        root=ROOT/entry;stage(f"ordinary-reference-{i+1}",root,digest(root),"reference",i+1,"ordinary")
    (temporary/"models.json").write_text(json.dumps(models,indent=2)+"\n")
    source_files=["src/freeze_final.py","src/continuous_policy.py","src/continuous.py","src/direct_actor.py","src/raw_vlm.py","src/infer_policies.py",
                  "src/score_navsim.py","src/score_policies.py","research/final-selection.md","config/final-families.json"]
    metadata=dict(status="frozen_on_complete_TUNE",utc=datetime.now(timezone.utc).isoformat(),development_scenes=SCENES,
                  contract_sha256=digest(ROOT/"config/final-families.json"),inputs=receipts,
                  source_code={p:digest(ROOT/p) for p in source_files},all_families=records,primary=primary,matched_control=control,
                  primary_name=f'primary-s{primary["point"]}',control_name=f'matched-control-s{control["point"]}',models_sha256=digest(temporary/"models.json"))
    (temporary/"selection.json").write_text(json.dumps(metadata,indent=2)+"\n")
    os.rename(temporary,DEST)
    print("Frozen",primary["campaign"],primary["group"],primary["point"],"vs",control["group"],control["point"],flush=True)
if __name__=="__main__":main()
