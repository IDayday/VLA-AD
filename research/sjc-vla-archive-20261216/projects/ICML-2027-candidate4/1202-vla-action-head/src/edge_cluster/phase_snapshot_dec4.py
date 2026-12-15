"""Write a reproducible end-of-window or interim inventory for the assigned scientific jobs."""
import argparse
from collections import Counter
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
from node import JOBS,TASK


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):h.update(block)
    return h.hexdigest()


def run(final):
    now=datetime.now(timezone.utc)
    quota=json.loads((TASK/"records/quota-45-samples.jsonl").read_text().splitlines()[-1])
    if final and (quota["event"]!="wind_down" or quota["remaining"]>45):
        raise ValueError("The recorded 45-percent trigger has not occurred")
    pool=TASK.parents[1]/"compute-pool/pools/main";jobs={n:[] for n in JOBS};count=Counter();queued=[]
    for file in (pool/"tasks").glob("c4*.json"):
        spec=read(file);group=spec.get("group","")
        wd=Path(spec.get("cwd","").replace("{workspace}",str(TASK.parents[1])))
        if not group.startswith("c4-vla1202-edge") or group.endswith("-admission") or wd!=TASK:continue
        receipt=pool/"results"/file.name;start=pool/"claims"/file.stem/"STARTED.json"
        if receipt.is_file():
            result=read(receipt);count[result["status"]]+=1
        elif start.is_file():
            c=read(start);node=c["owner"]["instance_id"]
            if node in jobs: jobs[node].append({"id":file.stem,"started":c["time"],"resources":spec["resources"]})
            count["RUNNING"]+=1
        elif (pool/"claims"/file.stem).exists():count["CLAIMED"]+=1
        else:
            count["QUEUED"]+=1
            if any(t in file.stem for t in ("repeat-native","supervision-repeat","scale-critics","scale-base","scale-aux","hugsim-proposals","navhard-refit","reactive-probe")):
                queued.append(file.stem)
    checkpoints={}
    for f in [TASK/"records/review-isolation-two-primary-iteration-03.json",TASK/"records/review-isolation-two-primary-direct-03.json",
              TASK/"results/two-primary-scorecard/current.json",TASK/"delivery/edge-g2-actual-action/manifest.json",
              TASK/"runtime/edge-full-support/evaluation/TEST/paired-controls.json",TASK/"runtime/edge-full-support/evaluation/NAVHARD/paired-controls.json",
              TASK/"runtime/edge-tie-fresh/external/complete.json",TASK/"runtime/edge-hugsim/formal-v1/complete.json",
              TASK/"runtime/edge-hugsim/proposals-v1/winner-native-paired.json",TASK/"runtime/edge-hugsim/proposals-v1/all-native-paired.json",
              TASK/"runtime/edge-hugsim/proposals-v1/native-soft-mix-native-paired.json",TASK/"runtime/edge-hugsim/proposals-v1/quality-and-route-contributions.json",
              TASK/"runtime/edge-hugsim/proposals-v1/first-decision-physical.json",
              TASK/"runtime/edge-full-support/navtest-refit-followup-v1/complete.json",TASK/"runtime/edge-full-support/navhard-refit-followup-v1/complete.json",
              TASK/"records/edge-cluster/wind-down-submissions-dec4.json",TASK/"runtime/edge-scale-support/official-closeout.json",
              TASK/"runtime/edge-scale-support/packed/complete.json",TASK/"runtime/edge-scale-support/context/complete.json",
              TASK/"runtime/edge-sparse-support/confirm/complete.json",TASK/"delivery/two-primary-reviewed/acceptance.json"]:
        if f.is_file():checkpoints[str(f.relative_to(TASK))]=digest(f)
    for p in (TASK/"runtime/edge-scale-support/evaluation").glob("*/*/*-verified.json"):
        checkpoints[str(p.relative_to(TASK))]=digest(p)
    duty=sorted((TASK/"records/edge-cluster").glob("duty-*/summary.json"))[-1]
    state={"utc":now.isoformat(),"beijing":now.astimezone(timezone(timedelta(hours=8))).isoformat(),
           "phase":"quota_wind_down" if final else "working_snapshot", "quota":quota,"assigned_nodes":list(JOBS),
           "queue_count_including_historical_attempts":dict(count),"active_jobs":jobs,"future_marker_gated_jobs":sorted(queued),
           "latest_cloud_duty":str(duty.relative_to(TASK)),"duty_summaries":{k:{m:n for m,n in v.items() if m!="tasks"} for k,v in read(duty)["nodes"].items()},
           "checkpoints_sha256":checkpoints}
    target=TASK/("records/phase-close-dec4.json" if final else "runtime/paper-dual-20261204/working-snapshot.json")
    dest=target.with_suffix(".partial");dest.write_text(json.dumps(state,indent=2,ensure_ascii=False)+"\n");dest.replace(target)
    print(state["beijing"],quota["remaining"],{n:[j["id"] for j in js] for n,js in jobs.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--final",action="store_true");a=p.parse_args();run(a.final)
