"""Outcome-blind stratified same-density native RL repeat and first-difference diagnostics."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import subprocess

import numpy as np

HERE=Path(__file__).resolve().parent
LOGS=HERE.parents[1]/"logs/hug"
RUN="replay16-a1"

def read(p):
    return json.loads(p.read_bytes())

def save(p,v):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)

def cases():
    source=LOGS/"h81-a1/protocol.json"
    strata=defaultdict(list)
    for r in read(source)["cases"]:
        if r["arm"]=="bb":
            strata[r["dataset"]].append(r)
    salt="hugsim-native-rl-null/1202-v1/"
    selected=[]
    for dataset,group in sorted(strata.items()):
        ordered=sorted(group,key=lambda r:hashlib.sha256((salt+r["reconstruction"]).encode()).hexdigest())
        selected+=ordered[:4]
    if len(selected)!=16 or len({r["reconstruction"] for r in selected})!=16:
        raise ValueError("Expected four independent reconstructions in each of four domains")
    spec=dict(parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),selection="lowest SHA256 of salt + reconstruction; four per source",salt=salt,
              cases=[{k:r[k] for k in ("scenario_id","reconstruction","dataset","seed","arm","controller")} for r in selected])
    return spec

def execute(manifest_only):
    contract=cases()
    target=LOGS/RUN/"strata.json"
    target.parent.mkdir(exist_ok=True)
    if target.exists() and read(target)!=contract:
        raise ValueError("Registered null roster changed")
    save(target,contract)
    argv=[HERE/"run.sh",RUN,"--arms","bb","--seed","20261122"]
    for r in contract["cases"]:
        argv+=["--scenario",r["scenario_id"]]
    if manifest_only:
        argv+=["--manifest-only"]
    subprocess.run(argv,check=True)

def first_difference(x,y,field):
    for i,(a,b) in enumerate(zip(x,y)):
        if a[field]!=b[field]:
            return i
    return None

def physical_compare(x,y,field):
    for i,(left,right) in enumerate(zip(x,y)):
        a,b=np.asarray(left[field]),np.asarray(right[field])
        if not np.array_equal(a,b):
            return dict(step=i,max_abs=float(np.max(np.abs(a-b),initial=0)) if a.shape==b.shape else None,
                        shapes=[list(a.shape),list(b.shape)])
    return None

def diagnostics(a,b):
    if a["case"]!=b["case"] or a["simulator_seed"]!=b["simulator_seed"]:
        raise ValueError("Mismatched scene, seed, controller or arm")
    traces=[]
    physical=[]
    for r in (a,b):
        root=Path(r["episode"])
        traces.append([json.loads(line) for line in (root/"factor-plans.jsonl").read_text().splitlines()])
        with (root/"data.pkl").open("rb") as stream:
            physical.append(pickle.load(stream)[0]["frames"])
    first={field:first_difference(*traces,field) for field in ("ego_speed","ego_accel","nav_command","input_sha256",
                                                 "noise_sha256","reasoning_sha256","il","rl","submitted")}
    phys={field:physical_compare(*physical,field) for field in ("ego_box","obj_boxes")}
    events=[]
    for i,f in enumerate(("ego_speed","ego_accel","nav_command","input_sha256","noise_sha256","reasoning_sha256","il","rl","submitted")):
        if first[f] is not None:
            events.append((first[f],i,f))
    for i,(f,row) in enumerate(phys.items(),start=10):
        if row:
            events.append((row["step"],i,"poststep_"+f))
    lengths=list(map(len,traces))
    if lengths[0]!=lengths[1]:
        events.append((min(lengths),-1,"episode_length"))
    first_observed=min(events) if events else None
    return dict(scenario=a["case"]["scenario_id"],dataset=a["case"]["dataset"],reconstruction=a["case"]["reconstruction"],
                seed=a["case"]["seed"],arm=a["case"]["arm"],trajectory_lengths=lengths,
                first_difference=first,poststep_first_difference=phys,
                earliest=dict(step=first_observed[0],field=first_observed[2]) if first_observed else None,
                hd=[a["score"]["hdscore"],b["score"]["hdscore"]],hd_delta=b["score"]["hdscore"]-a["score"]["hdscore"],
                score_maxabs=max(abs(a["score"][k]-b["score"][k]) for k in a["score"]),
                all_metric_exact=a["score"]==b["score"])

def compare(a,b,basename):
    parents={tuple(x["case"][k] for k in ("scenario_id","seed","arm")):x for x in read(a/"acceptance.json")["receipts"]}
    repeat=read(b/"acceptance.json")["receipts"]
    ordered=[diagnostics(parents[tuple(x["case"][k] for k in ("scenario_id","seed","arm"))],x) for x in repeat]
    rng=np.random.default_rng(20261202)
    groups=defaultdict(lambda:defaultdict(list))
    for x in ordered:
        groups[x["dataset"]][x["reconstruction"]].append(x["hd_delta"])
    signed=np.zeros(10000)
    absolute=np.zeros(10000)
    counts=np.zeros(10000)
    for group in groups.values():
        v=list(group.values())
        idx=rng.integers(0,len(v),(10000,len(v)))
        signed+=np.array([sum(z) for z in v])[idx].sum(axis=1)
        absolute+=np.array([np.abs(z).sum() for z in v])[idx].sum(axis=1)
        counts+=np.array([len(z) for z in v])[idx].sum(axis=1)
    deltas=np.array([x["hd_delta"] for x in ordered])
    summary=dict(episodes=len(ordered),reconstructions=len({x["reconstruction"] for x in ordered}),exact_score_count=sum(x["all_metric_exact"] for x in ordered),
                 score_endpoint="paired repeat minus original; 10,000 reconstruction-cluster percentile bootstrap samples within domain",
                 mean_hd_delta=float(deltas.mean()), interval=np.quantile(signed/counts,[.025,.975]).tolist(),
                 mean_absolute_hd_delta=float(np.abs(deltas).mean()),absolute_interval=np.quantile(absolute/counts,[.025,.975]).tolist(),
                 first_input_match=sum(x["first_difference"]["input_sha256"]!=0 for x in ordered),
                 all_noise_match=sum(x["first_difference"]["noise_sha256"] is None for x in ordered),
                 traces=ordered)
    save(b/basename,summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="traces"}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("register","run","summarize","density"))
    a=p.parse_args()
    if a.command in ("register","run"):
        execute(a.command=="register")
    elif a.command=="summarize":
        compare(LOGS/"h81-a1",LOGS/RUN,"null-summary.json")
    else:
        compare(LOGS/"dsw-density-paired-single",LOGS/"dsw-density-paired-double","first-divergence.json")
