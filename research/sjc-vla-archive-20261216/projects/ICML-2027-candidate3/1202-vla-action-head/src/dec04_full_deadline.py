"""Run a 16-card gate and complete development-set deadline policy evaluation on whole branches."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from dec04_interrupted_memory import DEST,chains
import dec04_issued_deadline as pilot
from dec04_node import NODE
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


OUT=ROOT/"evidence/resume-1204/recovery-issued-deadline-full"
REG=ROOT/"notes/recovery-deadline-full-development.md"
NATIVE=ROOT/"evidence/native/dec04-deadline-full-development"
STAGES=("gate","full")


def make_roster(stage):
    with np.load(DEST/"TUNE-dev/support.npz") as z:
        edges=z["edges"];tokens=z["token"];routes=chains(len(tokens),edges)
    loss=np.random.default_rng(20261204).random(len(edges))<.2
    branches=[{"requests":tokens[[r,*edges[es,1]]].tolist(),"loss":[False,*loss[es].tolist()]} for r,es in routes]
    rank=lambda b:hashlib.sha256(("full-deadline-gate/"+b["requests"][0]).encode()).digest()
    if stage=="gate":
        eligible=sorted((b for b in branches if len(b["requests"])>=3),key=rank)[:16]
        return [[{k:v[:3] for k,v in b.items()}] for b in eligible]
    groups=[[] for _ in range(16)];loads=np.zeros(16,int)
    for b in sorted(branches,key=lambda v:(-len(v["requests"]),rank(v))):
        i=int(loads.argmin());groups[i].append(b);loads[i]+=len(b["requests"])
    if loads.sum()!=1577 or len(branches)!=292 or len(edges)!=1285 or any(len(g[0]["requests"])<2 for g in groups):
        raise ValueError("Incomplete development partition or invalid warmup branch")
    return groups


def accept_stream(rows,branch,rule):
    if len(rows)!=len(branch["requests"]):raise ValueError("Missing calls in timed segment")
    prev=None
    for r,t,lost in zip(rows,branch["requests"],branch["loss"],strict=True):
        if (r["token"],r["loss"],r["prior_actuator"],r["input_prior"])!=(t,lost,prev,None if lost else prev):
            raise ValueError("The policy read a command different from its previously issued trajectory")
        events=r["events"]
        if set(events)!={"kinematic","base","complete"}:raise ValueError("Missing command-ready timestamp")
        before=[k for k in ("kinematic","base","complete") if events[k]["ready_ms"]<=500.]
        if not before or before[-1]!=r["source"] or events[before[-1]]["action"]!=r["issued_action"]:
            raise ValueError("Emitted a command outside the registered deadline rule")
        if r["dispatch_ms"]+1e-5<events[before[-1]]["ready_ms"]:raise ValueError("Dispatched a plan before it was ready")
        prev=r["issued_action"]


def validate_rank(path,group):
    receipt=read(path/"issued.json");panel=read(path/"panel.json")
    if (receipt["panel"]!=sha(path/"panel.json") or receipt["registration"]!=sha(REG) or
        panel["branches"]!=group or len(receipt["branches"])!=3*len(group)):
        raise ValueError("Inconsistent rank panel or incomplete coverage")
    entries={}
    for seq in receipt["branches"]:
        b,rule=seq["branch"],seq["rule"];key=(b,rule)
        if key in entries or rule not in pilot.ARMS:raise ValueError("Repeated deadline policy")
        accept_stream(seq["rows"],group[b],rule);entries[key]=seq["rows"]
    return entries


def rank_job(stage,rank):
    folder=OUT/stage/f"rank-{rank:02d}";folder.mkdir(parents=True,exist_ok=True)
    group=make_roster(stage)[rank]
    config={"stage":stage,"rank":rank,"device":os.environ["CUDA_VISIBLE_DEVICES"],"registration":sha(REG),
            "implementation":sha(Path(__file__)),"timing_service":sha(Path(pilot.__file__)),
            "n_requests":sum(len(b["requests"]) for b in group)}
    if (folder/"rank.json").is_file():
        prev=read(folder/"rank.json")
        if prev["configuration"]!=config or sha(folder/"issued.json")!=prev["trace"]:raise ValueError("Previous rank belongs to another run")
        validate_rank(folder,group);return
    pilot.OUT=folder;pilot.REG=REG;pilot.select_panel=lambda:group
    pilot.measure();validate_rank(folder,group)
    atomic_json(folder/"rank.json",{"status":"PASS","configuration":config,"trace":sha(folder/"issued.json")})


def run(stage):
    import socket
    if socket.gethostname()!=NODE:raise ValueError("The full experiment must use the assigned DLC")
    if stage=="full" and read(OUT/"gate/PASS.json")["status"]!="PASS":raise ValueError("Missing real 16-card gate")
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError("Exactly 16 distinct accelerators required")
    target=OUT/stage;target.mkdir(parents=True,exist_ok=True);processes=[]
    for r,dev in enumerate(devices):
        log=(target/f"worker-{r:02d}.log").open("a")
        p=subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).resolve()),"rank",stage,"--rank",str(r)],
                           env={**os.environ,"CUDA_VISIBLE_DEVICES":dev},stdout=log,stderr=subprocess.STDOUT)
        processes.append((p,log))
    statuses=[]
    for proc,log in processes:statuses.append(proc.wait());log.close()
    if any(statuses):raise RuntimeError(f"Deadline measurements incomplete {statuses}")
    groups=make_roster(stage);actions={r:{} for r in pilot.ARMS};stats={r:[] for r in pilot.ARMS}
    losses=0;refs=[]
    for rank,group in enumerate(groups):
        folder=target/f"rank-{rank:02d}";ref=read(folder/"rank.json")
        if sha(folder/"issued.json")!=ref["trace"]:raise ValueError("Unsealed timing trace")
        refs.append(ref["trace"]);entries=validate_rank(folder,group)
        for j,b in enumerate(group):
            losses+=sum(b["loss"])
            for rule in pilot.ARMS:
                for record in entries[j,rule]:
                    t=record["token"]
                    if t in actions[rule]:raise ValueError("Overlapping deadline branches")
                    actions[rule][t]=record["issued_action"];stats[rule].append(record)
    count=48 if stage=="gate" else 1577
    if any(len(actions[r])!=count for r in pilot.ARMS):raise ValueError("Wrong deadline population")
    metrics={}
    for rule,obs in stats.items():
        metrics[rule]={"ready_counts":{k:sum(r["source"]==k for r in obs) for k in ("complete","base","kinematic")},
                       "late_final_changes":sum(r["issued_action"]!=r["events"]["complete"]["action"] for r in obs),
                       "dispatch_median_p95_ms":np.quantile([r["dispatch_ms"] for r in obs],[.5,.95]).tolist()}
    if stage=="full":
        from tracking_geometry import load_vocabulary
        vocab=load_vocabulary();tokens=read(ROOT/"evidence/native/tune-panels/dev.json")["tokens"];specs=[]
        for rule in pilot.ARMS:
            action=np.array([actions[rule][t] for t in tokens],np.int32);p=target/(rule+".npz")
            np.savez_compressed(p,token=tokens,action_id=action,poses=vocab[action])
            specs.append({"name":rule,"path":str(p),"interval":.1,"sha256":sha(p)})
        atomic_json(target/"policies.json",{"policies":specs})
    atomic_json(target/"PASS.json",{"status":"PASS","node":NODE,"gpus":16,"stage":stage,"registered":sha(REG),
                "requests":count,"actual_trajectories":3*count,"suites":sum(map(len,groups)),"lost_edges":int(losses),
                "summary":metrics,"rank_traces":refs})


def check_smoke():
    original=ROOT/"evidence/resume-1204/recovery-issued-deadline";d=read(original/"issued.json");p=read(original/"panel.json")
    for seq in d["branches"]:accept_stream(seq["rows"],p["branches"][seq["branch"]],seq["rule"])
    groups=make_roster("full");gate=make_roster("gate")
    spans=[sum(len(b["requests"]) for b in g) for g in groups]
    source=read(original/"PASS.json")
    if source["requests"]!=32 or len(d["branches"])!=12:raise ValueError("Incomplete DSW checkpoint")
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/"DSW-CHECK.json",{"status":"PASS","dsw_traces_checked":96,"same_measured_service":sha(Path(pilot.__file__)),
               "source":sha(original/"issued.json"),"native_score":sha(original/"PASS.json"),"gate_branches":len(gate),
               "full_rank_request_counts":spans,"registration":sha(REG)})
    print("DSW",len(d["branches"]),spans,flush=True)


def open_scores():
    from dec04_outage_expectation import native
    full=read(OUT/"full/PASS.json")
    ds,tok,cases,_,clusters,_=native.cohort("tune-dev","v2.2")
    if full["requests"]!=1577 or read(NATIVE/"PASS.json")["status"]!="PASS":raise ValueError("Incomplete full benchmark")
    frames={r["name"]:native.load_scores(r,tok,cases,native.score.V2_FIELDS,False).loc[tok]
            for r in native.native_rows(NATIVE/"v2.2",pilot.ARMS,ds,"v2.2",tok)}
    for rule,frame in frames.items():
        with np.load(OUT/"full"/(rule+".npz")) as a:
            np.testing.assert_array_equal(a["token"],tok);np.testing.assert_array_equal(a["action_id"],frame["action_id"])
    values={r:frame["score"].to_numpy()[:,None] for r,frame in frames.items()};recordings=[clusters[t] for t in tok]
    diff={r:native.contrasts([values[r]],[values["base"]],recordings,["score"],10000,20261204)["score"]
          for r in ("frames","student")}
    atomic_json(OUT/"opened.json",{"status":"PASS","requests":1577,"recordings":len(set(recordings)),"full":sha(OUT/"full/PASS.json"),
               "official_native":sha(NATIVE/"v2.2/summary.json"),"deadline_ms":500,"paired":diff,"timings":full["summary"]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("run","rank","smoke","open"))
    p.add_argument("stage",nargs="?",choices=STAGES);p.add_argument("--rank",type=int);a=p.parse_args()
    if a.action=="smoke":check_smoke()
    elif a.action=="open":open_scores()
    elif a.action=="rank":rank_job(a.stage,a.rank)
    else:run(a.stage)
