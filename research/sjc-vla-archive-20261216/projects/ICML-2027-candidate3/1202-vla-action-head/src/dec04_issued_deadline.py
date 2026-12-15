"""Dispatch genuinely available commands at a fixed deadline and score the resulting short streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import hashlib
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter_ns

import numpy as np

from dec04_interrupted_memory import DEST, chains
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha


OUT=ROOT/"evidence/resume-1204/recovery-issued-deadline"
REG=ROOT/"notes/recovery-actual-command-deadline.md"
LIMIT=500_000_000
ARMS=("base","frames","student")


def select_panel():
    with np.load(DEST/"TUNE-dev/support.npz") as z:
        edges=z["edges"];tokens=z["token"]
        routes=[(root,path) for root,path in chains(len(tokens),edges) if len(path)>=7]
        routes.sort(key=lambda item:hashlib.sha256(("deadline-branches-dec04/"+tokens[item[0]]).encode()).digest())
        rng=np.random.default_rng(20261204)
        return [{"requests":tokens[[root,*edges[path[:7],1]]].tolist(),"loss":[False,*(rng.random(7)<.2).tolist()]}
                for root,path in routes[:4]]


def geometry(input_,vocab):
    cur,old=input_.ego_statuses[-1],input_.ego_statuses[-2]
    delta=cur.ego_pose[2]-old.ego_pose[2]
    omega=np.arctan2(np.sin(delta),np.cos(delta))/.5
    t=np.arange(1,9)*.5
    speed=float(cur.ego_velocity[0])
    if abs(omega)<1e-7:x=speed*t;y=np.zeros_like(x)
    else:x=speed*np.sin(omega*t)/omega;y=speed*(1-np.cos(omega*t))/omega
    first=np.stack((x,y),axis=1)
    return int(np.argmin(np.sum((vocab[:,4::5,:2]-first)**2,axis=(1,2))))


def measure():
    import torch
    sys.path.insert(0,str(ROOT/"cache/vlm-deps"))
    from credit_inertia_agentinput import model_inputs,tracker_state,OVERLAP_STEPS
    from credit_inertia_agentinput_export import requests,load_request
    from hidden_plan_train import STRENGTH
    from lazy_inertia import select
    from policy_credit_features import encode
    from replan_latency import Engine
    from spatial_vlm_head import SpatialFrame
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(parents=True,exist_ok=True);panel=select_panel()
    atomic_json(OUT/"panel.json",{"registration":sha(REG),"branches":panel})
    engine=Engine(OUT/"runtime");vocab=engine.tr.vocabulary
    catalog={r["token"]:r for r in requests("TUNE-dev")}
    data={t:load_request(catalog[t])[0] for b in panel for t in b["requests"]}
    def frame(entry):
        f,x=engine.scene(entry)
        def width(t):return t.expand(16,*t.shape[1:]).contiguous()
        return SpatialFrame(width(f.prefix),width(f.grid),width(f.calibration)),width(x)

    @torch.inference_mode()
    def compute(inp,prior,lost,rule,publish):
        now,old,local=model_inputs(inp);f,x=frame(now)
        ids,q,ft,lead=encode(engine.actor,f,x)
        base=int(lead[0]);publish("base",base)
        if lost and rule=="student":
            with torch.autocast("cuda",dtype=torch.bfloat16):
                soft=torch.stack([net(ft,engine.motion[ids],x).sigmoid() for net in engine.net]).mean(0)
            full=int(ids[0,(q+STRENGTH*engine.alpha*soft)[0].argmax()])
        elif (lost and (rule=="base" or old is None)) or (not lost and prior is None):
            full=base
        else:
            indices=ids[0].cpu().numpy();utility=q[0].cpu().numpy();history=None
            def compatibility(slots):
                nonlocal history
                if history is None:
                    word=prior
                    if lost:
                        f,x=frame(old)
                        with torch.autocast("cuda",dtype=torch.bfloat16):action,_=engine.actor.decide(f,x)
                        word=int(action[0])
                    history=engine.tr.run(tracker_state(local[-2],prior=True),vocab[[word]])
                current=engine.tr.run(tracker_state(local[-1]),vocab[indices[slots]])
                return engine.tr.comfort_matrix(history,current,OVERLAP_STEPS)[0]
            chosen,_=select(utility,.01,compatibility,group=4);full=int(indices[chosen])
        publish("complete",full)

    log=[]
    with ThreadPoolExecutor(max_workers=1) as thread:
        first=data[panel[0]["requests"][1]]
        for r in ARMS:thread.submit(compute,first,None,True,r,lambda k,a:None).result()
        for number,branch in enumerate(panel):
            for rule in np.roll(ARMS,-number%3).tolist():
                prior=None;rows=[]
                for step,(token,lost) in enumerate(zip(branch["requests"],branch["loss"],strict=True)):
                    inp=data[token];torch.cuda.synchronize();start=perf_counter_ns();end=start+LIMIT
                    standby=geometry(inp,vocab)
                    guard=Lock();events={"kinematic":(perf_counter_ns(),standby)}
                    def publish(k,v):
                        with guard:events[k]=(perf_counter_ns(),v)
                    future=thread.submit(compute,inp,None if lost else prior,lost,rule,publish)
                    try:future.result(timeout=max(0.,(end-perf_counter_ns())/1e9))
                    except TimeoutError:pass
                    with guard:
                        available=[(k,v) for k,v in events.items() if v[0]<=end]
                        if not available:raise ValueError("No command was available before the dispatch cutoff")
                        stage,(_,issued)=available[-1]
                        dispatch=perf_counter_ns()
                    # Only this command reaches the actuator and becomes the next retained state.
                    previous=prior;prior=issued
                    future.result()
                    rows.append({"token":token,"step":step,"loss":lost,"input_prior":None if lost else previous,
                                 "prior_actuator":previous,"issued_action":issued,"source":stage,
                                 "dispatch_ms":(dispatch-start)/1e6,"events":{k:{"ready_ms":(v[0]-start)/1e6,"action":v[1]} for k,v in events.items()}})
                log.append({"branch":number,"rule":rule,"rows":rows})
    atomic_json(OUT/"issued.json",{"status":"PASS","panel":sha(OUT/"panel.json"),"registration":sha(REG),
                "deadline_ms":500,"hardware":torch.cuda.get_device_name(0),"branches":log})
    print("issued",sum(len(g["rows"]) for g in log),flush=True)


def score():
    from collections import Counter
    from tracking_geometry import load_vocabulary
    sys.path.insert(0,str(DEST))
    import native_rewards as nr
    issued=read(OUT/"issued.json");panel=read(OUT/"panel.json")
    if issued["registration"]!=sha(REG) or issued["panel"]!=sha(OUT/"panel.json"):raise ValueError("Changed panel or policy")
    vocab=load_vocabulary();cases,_,_=nr.score.population("TUNE","v2.2")
    nr.score_many.initialize("v2.2","TUNE",OUT/"native-runtime")
    by={}
    for seq in issued["branches"]:
        for r in seq["rows"]:by.setdefault(r["token"],set()).add(r["issued_action"])
    jobs=[(t,cases[t],[(.1,vocab[word],word) for word in sorted(words)]) for t,words in by.items()]
    rec,info=nr.score_many.evaluate_block(jobs,"v2.2","TUNE")
    lookup={(t,int(word)):rows[ix] for t,rows,binding in rec for ix,word in binding}
    results={};scores={};counts={};late={};per_branch={}
    for rule in ARMS:
        rr=[];all_scores=[];summaries=[];late_calls=[]
        for b,group in enumerate(panel["branches"]):
            rows=next(v["rows"] for v in issued["branches"] if (v["branch"],v["rule"])==(b,rule))
            if [r["token"] for r in rows]!=group["requests"] or [r["loss"] for r in rows]!=group["loss"]:raise ValueError("Unpaired stream")
            choices=[];prev=None
            for r in rows:
                if r["prior_actuator"]!=prev or r["input_prior"]!=(None if r["loss"] else prev):raise ValueError("Next call did not use the dispatched command")
                prev=r["issued_action"];choices.append(lookup[r["token"],prev])
                if r["events"][r["source"]]["ready_ms"]>500 or r["events"][r["source"]]["action"]!=prev:raise ValueError("Late command issued")
                if r["events"]["complete"]["ready_ms"]>500:late_calls.append(r)
            ec=np.r_[np.nan,nr.pair_comfort(choices[:-1],choices[1:])]
            point=nr.compute_scores(choices,ec)
            rr.extend(rows);all_scores.extend(point)
            summaries.append({"branch":b,"score":point.tolist(),"ec":[None if np.isnan(v) else float(v) for v in ec]})
        per_branch[rule]=summaries
        counts[rule]=dict(Counter(r["source"] for r in rr))
        late[rule]={"late_final":len(late_calls),"late_changes":sum(r["issued_action"]!=r["events"]["complete"]["action"] for r in late_calls),
                    "p95_dispatch_ms":float(np.quantile([r["dispatch_ms"] for r in rr],.95))}
        scores[rule]=float(100*np.mean(all_scores))
    joint=len(by);loss=sum(sum(v["loss"]) for v in panel["branches"])
    text=(r"\paragraph{Issuing commands under a deadline.} On four separately selected eight-request development segments "
          f"we used a common 500\\,ms dispatch rule and the same {loss} simulated losses across 28 incoming edges. "
          "A separate thread issued the latest completed command at the deadline. If neural inference had yet to finish its first stage, a constant-speed, constant-turn-rate estimate supplied a vocabulary command. Every subsequent step used the command actually issued. "
          f"Native scores on these 32 requests were {scores['base']:.3f} for the base restart, {scores['frames']:.3f} for the four-frame fallback and {scores['student']:.3f} for the student. "
          "Inputs were predecoded and each unfinished computation was drained before the next request. Four short segments do not estimate population-wide real-time performance.")
    atomic_json(OUT/"PASS.json",{"status":"PASS","registration":sha(REG),"issued_sha256":sha(OUT/"issued.json"),
               "requests":joint,"incoming_edges":28,"unique_loss_edges":int(loss),"native_calls":info["native_calls"],
               "sources":counts,"late":late,"scores_points":scores,"native_by_branch":per_branch,"paper_summary_tex":text})
    print(scores,counts,late,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("step",choices=("measure","score"));a=p.parse_args()
    (measure if a.step=="measure" else score)()
