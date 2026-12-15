"""Exercise both actual fallbacks on calibrated development requests with real state loss."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from dec04_interrupted_memory import DEST,chains
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


def roster(z,count):
    edges=z["edges"];base=z["base_slot"]
    selected=[]
    for root,path in chains(len(base),edges):
        if len(path)<4:continue
        head=path[:6]
        # This is a mechanical branch-coverage fixture, restricted to development.
        # Select using only the existence of distinct frozen outputs, before any native score lookup.
        for k in range(1,len(head)-1):
            j=edges[head[k],1]
            if z["r01"][j]!=base[j]:
                selected.append((root,head,k+1));break
        if len(selected)==count:return selected
    raise ValueError("Unable to test distinct fallback decisions")


def dense_command(agent,inp,last_action,reconstruct):
    from credit_inertia_agentinput import model_inputs,tracker_state,OVERLAP_STEPS
    now,old,state=model_inputs(inp)
    best,ids,q=agent.emit(now)
    if reconstruct and old is not None:
        last_action=agent.emit(old,prior=True)
    if last_action is None:return int(best)
    previous=agent.tracker.run(tracker_state(state[-2],prior=True),agent.tracker.vocabulary[[last_action]])
    current=agent.tracker.run(tracker_state(state[-1]),agent.tracker.vocabulary[ids])
    mask=agent.tracker.comfort_matrix(previous,current,OVERLAP_STEPS)[0]
    return int(ids[(q.astype(float)+agent.beta*np.log(.01+.99*mask)).argmax()])


def evaluate(which=0,count=2,device="cuda:0",dest=None,indices=None):
    from recovering_driving_agent import RecoveringDrivingAgent
    from credit_inertia_agentinput_export import load_request,requests
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=DEST/"TUNE-dev/support.npz"
    if sha(source)!=read(source.with_suffix(".json"))["support_sha256"]:raise ValueError("Changed inputs")
    with np.load(source) as pack:z={k:pack[k] for k in pack.files}
    wanted=list(range(which,which+count)) if indices is None else indices
    options=roster(z,1+max(wanted))
    chosen=[options[i] for i in wanted]
    rows={r["token"]:r for r in requests("TUNE-dev")}
    out=dest or DEST/"api-dsw";out.mkdir(parents=True,exist_ok=True)
    agent=RecoveringDrivingAgent(device=device,beta=.01,runtime=out/"runtime")
    agent.initialize()
    logs=[];observed_difference=0
    for root,path,interrupt in chosen:
        indices=[root,*z["edges"][path,1]]
        data=[]
        for i in indices:
            inp,_=load_request(rows[z["token"][i]])
            if inp.cameras[-1].cam_f0.image is None:raise ValueError("Need a decoded current image")
            data.append(inp)
        selected={}
        for beta in (.01,.04):
            name="01" if beta==.01 else "04"
            for rule in ("base","reconstruct"):
                agent.beta=beta;agent.recovery=rule;agent.reset()
                cached_prior=None;last_issued=None;records=[]
                for step,(i,inp) in enumerate(zip(indices,data,strict=True)):
                    lost=step==interrupt
                    if lost:
                        agent.discard_memory()
                        if agent.previous_action is not None:raise ValueError("Discard failed")
                    before=agent.previous_action
                    if not lost and before!=last_issued:raise ValueError("The last issued action was not preserved")
                    value=agent.compute_trajectory(inp)
                    act=agent.previous_action
                    np.testing.assert_array_equal(value.poses,agent.tracker.vocabulary[act].astype(np.float32))
                    dense=dense_command(agent,inp,before,lost and rule=="reconstruct")
                    if dense!=act:raise ValueError(f"Dense raw-input decisions disagree at {z['token'][i]}: {dense} vs {act}")
                    if step==0 or (lost and rule=="base"):
                        expected=z["base_slot"][i]
                    elif lost:
                        expected=z["r"+name][i]
                    else:
                        expected=z["t"+name][path[step-1],cached_prior]
                    records.append({"token":str(z["token"][i]),"outage":lost,
                        "prior_action_at_call":before,"issued_id":act,"dense_raw_id":dense,
                        "fixed_batch_id":int(z["ids"][i,expected])})
                    cached_prior=expected;last_issued=act
                selected[(beta,rule)]=records[interrupt]["issued_id"]
                logs.append({"beta":beta,"recovery":rule,"steps":records})
            observed_difference+=int(selected[beta,"base"]!=selected[beta,"reconstruct"])
    if observed_difference<1 and indices is None:raise ValueError("The DSW fallback branches were not behaviorally distinct")
    result={"status":"PASS","real_request_calls":sum(len(r["steps"]) for r in logs),
            "nonidentical_fallback_pairs":observed_difference,"development_branches":len(chosen),
            "raw_vs_fixed_batch_differences":sum(v["issued_id"]!=v["fixed_batch_id"] for r in logs for v in r["steps"]),
            "support":sha(source),"class_sha256":sha(ROOT/"src/recovering_driving_agent.py"),
            "policy_traces":logs}
    atomic_json(out/"PASS.json",result)
    print("real request calls",result["real_request_calls"],"changed fallback pairs",observed_difference,flush=True)


def gate():
    from dec04_node import require_pod
    require_pod()
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError("The actual verification gate requires 16 distinct assigned devices")
    if read(DEST/"api-dsw/PASS.json")["status"]!="PASS":raise ValueError("Missing actual raw-input DSW fixture")
    out=DEST/"api-gate";out.mkdir(exist_ok=True)
    children=[]
    for i,device in enumerate(devices):
        rank=out/f"rank-{i:02d}";rank.mkdir(exist_ok=True)
        log=(rank/"worker.log").open("a")
        argv=[sys.executable,"-B",str(Path(__file__).resolve()),"--indices",str(i),str((i+1)%16),"--out",str(rank)]
        child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"CUDA_VISIBLE_DEVICES":device})
        children.append((child,log,rank))
    for child,log,_ in children:
        child.wait();log.close()
    if any(child.returncode for child,_,_ in children):raise RuntimeError("Raw-input outage gate failed")
    seen={};ncalls=0;total_diff=0;fallback_pairs=0
    for _,_,rank in children:
        d=read(rank/"PASS.json");ncalls+=d["real_request_calls"];total_diff+=d["raw_vs_fixed_batch_differences"]
        fallback_pairs+=d["nonidentical_fallback_pairs"]
        for r in d["policy_traces"]:
            key=(r["steps"][0]["token"],r["beta"],r["recovery"])
            seen.setdefault(key,[]).append(r["steps"])
    if not fallback_pairs or len(seen)!=64 or any(len(v)!=2 or v[0]!=v[1] for v in seen.values()):
        raise ValueError("Different physical devices did not reproduce the same branch")
    atomic_json(out/"PASS.json",{"status":"PASS","devices":len(devices),"unique_branches":16,
                "replicas_per_condition":2,"unique_policy_branches":len(seen),"real_request_calls":ncalls,
                "raw_vs_fixed_batch_differences_across_replicas":total_diff,"nonidentical_fallback_pairs_across_replicas":fallback_pairs,
                "all_raw_choices_match_dense_physical_reference":True,"cross_device_disagreements":0})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--start",type=int,default=0)
    p.add_argument("--count",type=int,default=2);p.add_argument("--out",type=Path)
    p.add_argument("--indices",nargs="+",type=int);p.add_argument("--gate",action="store_true")
    a=p.parse_args()
    if a.gate:gate()
    else:evaluate(a.start,a.count,dest=a.out,indices=a.indices)
