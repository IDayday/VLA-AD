"""Supervise this campaign through the public monitor and release verified checkpoints."""
from pathlib import Path
import argparse
import json
import sys
import time
import torch

from source_data import ROOT,read,write,digest
RUN=ROOT/"runs/selected65k-v2-b192-e04-r2"
TRIAL=ROOT/"runs/selected65k-v2-smoke48-r2"
from stage5_state import checkpoint_files,checkpoint_receipt

sys.path.insert(0,str(ROOT.parents[2]/"compute-pool"))
from poollib.common import Pool
from poollib.monitor import snapshot

POOL=Pool(ROOT.parents[2]/"compute-pool/pools/main")
GROUP="edge1210-s6-selected65k-v2-r2"


def accept_trial():
    gate=ROOT/"records/smoke48-accepted.json"
    if gate.exists():
        return
    for i in range(3):
        result=POOL.path/"results"/f"{GROUP}-smoke48-r{i}.json"
        if not result.exists():
            return
        assert read(result)["status"]=="COMPLETE"
    checkpoints=[]
    for phase in ("first-epoch","resume"):
        for i in range(3):
            assert read(TRIAL/phase/f"done-rank-{i}.json")["status"]=="PASS"
    for epoch,step in ((1,3),(2,6)):
        row=read(TRIAL/"train"/f"epoch-{epoch:02}.json")
        assert (row["status"],row["world_size"],row["step"],row["max_steps"])==("PASS",48,step,6)
        folder=Path(row["checkpoint"])
        assert row["files"]==checkpoint_receipt(folder,48)
        assert set(row["files"])==set(checkpoint_files(48))
        assert read(TRIAL/"train"/f"training-audit-{epoch:02}.json")["status"]=="PASS"
        scheduler=torch.load(folder/"scheduler.pt",map_location="cpu",weights_only=False)
        assert scheduler["last_epoch"]==step
        for rank in range(48):
            sampler=read(folder/f"sampler-state-{rank:02}.json")
            assert (sampler["optimizer_step"],sampler["rank"],sampler["epoch_complete"])==(step,rank,True)
        checkpoints.append(dict(epoch=epoch,step=step,checkpoint=str(folder),files=len(row["files"]),
                                sampler_ranks=48,rng_ranks=48))
    for step in (1,4):
        probe=read(TRIAL/"train"/f"synchronized-step-{step:05}.json")
        assert probe["status"]=="PASS" and probe["world_size"]==48 and probe["max_abs_difference"]==0
    for step in (1,3,6):
        weights=read(TRIAL/"train"/f"weights-step-{step:05}.json")
        assert weights["world_size"]==48 and abs(weights["normalized_weight_sum"]-192)<.001
    write(gate,dict(status="PASS",world_size=48,pods=read(TRIAL/"cluster.json")["pods"],
          global_batch=192,micro_batch=1,accumulation=4,restored=True,trial=str(TRIAL),checkpoints=checkpoints,
          source_weights={"navsim":1.0,"simscale4":0.5},code=digest(Path(__file__))))
    print(json.dumps(dict(event="SMOKE48_ACCEPTED",formal_run=str(RUN))),flush=True)


def report(state):
    tasks=state["tasks"]
    subjects={t["id"] for t in tasks}
    subjects.update(t["node"] for t in tasks if "node" in t)
    alerts=[a for a in state["alerts"] if a["subject"] in subjects]
    nodes=[n for n in state["nodes"] if n.get("node") in subjects]
    view=dict(time=state["time"],tasks=tasks,alerts=alerts,nodes=nodes,all_complete=state["all_complete"])
    write(ROOT/"records/campaign-live.json",view)
    output=dict(time=state["time"],tasks={t["id"]:t["status"] for t in tasks},alerts=alerts)
    progress=RUN/"train/progress.json"
    if progress.exists():
        output["training"]=read(progress)
    scores=[]
    for epoch in range(1,5):
        t=RUN/f"navtest-epoch-{epoch:02}.json"
        h=RUN/f"navhard-epoch-{epoch:02}-20261121.json"
        if t.exists() or h.exists():
            row=dict(epoch=epoch)
            if t.exists():
                v=read(t)
                row.update(pdms=v["pdms"],epdms=v["epdms"])
            if h.exists():
                v=read(h)
                row.update(navhard=v["value"])
            scores.append(row)
    if scores:
        output["scores"]=scores
    print(json.dumps(output),flush=True)
    if alerts:
        raise SystemExit(2)
    return state["all_complete"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seconds",type=int,default=43200)
    args=parser.parse_args()
    start=time.monotonic()
    while True:
        try:
            accept_trial()
            state=snapshot(POOL,GROUP,180)
            done=report(state)
        except OSError as exc:
            print("Transient filesystem check",repr(exc),flush=True)
            time.sleep(5)
            continue
        if done:
            print("CAMPAIGN_PROCESSES_COMPLETE",flush=True)
            return
        if time.monotonic()-start>=args.seconds:
            raise SystemExit(3)
        time.sleep(60)


if __name__=="__main__":
    main()
