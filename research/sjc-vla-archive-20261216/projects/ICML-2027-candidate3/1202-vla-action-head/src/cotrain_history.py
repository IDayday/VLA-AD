"""Independent 1024-command ensembles on the same four official observed slots."""

import argparse
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic

import numpy as np

from credit_inertia import DATA, DEV, GRID, TASK, identity, metadata, observation, publish, read, shift
from credit_inertia_agentinput import OVERLAP_STEPS, model_inputs
from credit_inertia_agentinput_export import load_arrays, load_request, pack, requests
from credit_inertia_formal_data import frame_window
from tracking_geometry import activate_runtime


HOME = TASK / "cache/cotrain-history-v1"
SPEC = TASK / "configs/cotrain-formal-full-v1/policies.json"
PROTOCOL = TASK / "notes/cotrain-history-contract.md"
CONTRACT_SHA = "136a7903d43ee91de8a79d5218b969faa14c84eedaa3e37ec5018b63e8f5075f"
NAMES = ("cotrain-extra_real-ensemble", "cotrain-synthetic_both-ensemble")
METHODS = ("ctra", "history-vla", "online")
SIZES = {"TRAIN-fixture": 4, "TUNE-dev": 1577, "TUNE-confirmation": 15859, "TEST": 12146, "NAVHARD": 5912}


def models():
    freeze = read(SPEC)
    if identity(PROTOCOL)!=CONTRACT_SHA or freeze["training_count"]!=85813 or freeze["interval"]!=.5:
        raise ValueError("The independently trained command model was not kept frozen")
    result = [next(p for p in freeze["policies"] if p["name"]==name) for name in NAMES]
    for spec in result:
        if spec["kind"]!="clean" or spec["sensor"]!="front" or spec["dense_choices"]!=1024 or (
                spec["budget"]!=64 or len(spec["members"])!=4 or identity(Path(spec["geometry_file"]))!=freeze["geometry_sha256"]):
            raise ValueError("Different independent vocabulary or frozen four-seed ensemble")
    return result


def population(scope):
    if scope!="TRAIN-fixture":
        result=requests(scope)
    else:
        source=metadata("TRAIN")
        by_frame={(r["log_name"],r["frame_index"]):r for r in source.values()}
        for row in sorted(source.values(),key=lambda x:(x["log_name"],x["frame_index"])):
            block=[by_frame.get((row["log_name"],row["frame_index"]+i)) for i in range(4)]
            if any(item is None for item in block):
                continue
            ticks=[observation(frame_window(item)[1][-1],row["session"]) for item in block]
            if all(shift(a,b)==OVERLAP_STEPS for a,b in zip(ticks[:-1],ticks[1:],strict=True)):
                result=block
                break
        else:
            raise ValueError("No true consecutive four-request TRAIN fixture")
    if len(result)!=SIZES[scope]:
        raise ValueError("Different number of official requests")
    return result


def contract(scope):
    import hashlib
    rows=population(scope)
    tokens=hashlib.sha256("\n".join(r["token"] for r in rows).encode()).hexdigest()
    return {"scope":scope,"policy_specs_sha256":identity(SPEC),"contract_sha256":CONTRACT_SHA,
            "token_order_sha256":tokens,"freeze_rows":SIZES[scope],"grid":list(GRID),
            "vocab_size":1024,"command_samples":8,"command_dt":.5,"simulated_samples":40,"simulated_dt":.1}


def score(policy, prefix, state):
    import torch
    from torch.nn.functional import log_softmax

    menu=torch.arange(1024,device=state.device).expand(len(state),-1)
    member_scores=[]
    for head in policy.heads:
        value,prior,_,_,_,_=head.decode(prefix,state,menu,policy.budget)
        member_scores.append(value.mean(-1)+policy.prior*log_softmax(prior,dim=-1))
    scores=torch.stack(member_scores).mean(0)
    if scores.shape!=menu.shape or not torch.isfinite(scores).all():
        raise ValueError("Canonical four-member decoder failed to score all 1024 actions")
    return scores


def work(scope, root, rank, world):
    sys.path.insert(0,str(TASK/"cache/vlm-deps"))
    import torch
    from deploy_policy import FrozenPolicy
    from vlm_prefix import ReCogDrivePrefix, configure_runtime

    started=monotonic()
    folder=root/f"rank-{rank:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    activate_runtime("v2.2",folder/"runtime/navsim")
    configure_runtime(folder/"runtime/vlm")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows=population(scope)
    stamp=contract(scope)
    indices=np.array_split(np.arange(len(rows)),world)[rank]
    if torch.cuda.device_count()!=1:
        raise ValueError("Independent policy requires an actual assigned card")
    device=torch.device("cuda:0")
    ensemble=[FrozenPolicy(model,device) for model in models()]
    for head in ensemble:
        if head.commands.shape!=(1024,8,3) or head.interval!=.5:
            raise ValueError("Wrong independent command clock")
    torch.testing.assert_close(ensemble[0].commands,ensemble[1].commands,atol=0,rtol=0)
    vlm=ReCogDrivePrefix(str(device))
    cur, old_ids, local, base_audits=[],[],[],0
    prior_checks=0

    def tensors(views):
        encoded=[vlm.encode(v.rgb,v.history) for v in views]
        return tuple(torch.as_tensor(np.stack([x[key] for x in encoded]),device=device) for key in ("prefix","aux"))

    for start in range(0,len(indices),16):
        ix=indices[start:start+16]
        now, before, mapping=[],[],[]
        for i in ix:
            typed,_=load_request(rows[i])
            active,earlier,state=model_inputs(typed)
            local.append(state)
            now.append(active)
            if earlier is not None:
                mapping.append(len(now)-1)
                before.append(earlier)
        frame=tensors(now)
        past=tensors(before) if before else None
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
            current=torch.stack([score(m,*frame) for m in ensemble],dim=1)
            prior=np.full((len(now),2),-1,dtype=np.int16)
            if start==0:
                for j,m in enumerate(ensemble):
                    baseline,_=m.decide(*frame)
                    torch.testing.assert_close(baseline,current[:,j].argmax(dim=1),atol=0,rtol=0)
                    base_audits+=len(now)
            if past is not None:
                for j,m in enumerate(ensemble):
                    decision,_=m.decide(*past)
                    if start==0:
                        torch.testing.assert_close(decision,score(m,*past).argmax(dim=1),atol=0,rtol=0)
                        prior_checks+=len(before)
                    prior[mapping,j]=decision.cpu().numpy()
        cur.append(current.float().cpu().numpy())
        old_ids.append(prior)
    scores=np.concatenate(cur)
    ids=np.argsort(-scores,axis=-1,kind="stable")[...,:64]
    base=np.argmax(scores,axis=-1)
    np.testing.assert_array_equal(ids[...,0],base)
    out=folder/"views.npz"
    pack(out,token=np.array([rows[i]["token"] for i in indices]),index=indices,score=scores,
         menu=ids.astype(np.int16),base=base.astype(np.int16),prior_id=np.concatenate(old_ids),local=np.stack(local))
    publish(folder/"PASS.json",{"status":"PASS","contract":stamp,"world":world,"indices":indices.tolist(),
            "views_sha256":identity(out),"base_full_replays":base_audits,"prior_full_replays":prior_checks,
            "peak_gpu_allocated_bytes":torch.cuda.max_memory_allocated(),"seconds":monotonic()-started})


def launch(scope, world):
    if scope not in ("TRAIN-fixture","TUNE-dev"):
        receipt=read(HOME/"TUNE-dev/SELECTION.json")
        if receipt["result"]!="UPGRADE" or receipt["contract"]!=contract("TUNE-dev"):
            raise ValueError("Formal scope lacks the predeclared development promotion")
    root=HOME/scope
    root.mkdir(parents=True,exist_ok=True)
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    if len(devices)!=world or len(set(devices))!=world:
        raise ValueError("Expected allocated physical accelerator cards")
    stamp=contract(scope)
    start=monotonic()
    jobs=[]
    for rank,device in enumerate(devices):
        logfile=(root/f"rank-{rank:02d}.log").open("w")
        cmd=[sys.executable,"-B","-u",__file__,"--scope",scope,"--world",str(world),"--rank",str(rank)]
        job=subprocess.Popen(cmd,env={**os.environ,"CUDA_VISIBLE_DEVICES":device},stdout=logfile,stderr=subprocess.STDOUT)
        jobs.append((job,logfile))
    fails=[]
    for rank,(job,logfile) in enumerate(jobs):
        code=job.wait()
        logfile.close()
        if code:
            fails.append((rank,code))
    if fails:
        raise RuntimeError(f"Actual independent action head ranks failed: {fails}")
    data, proofs=[],[]
    for rank,indices in enumerate(np.array_split(np.arange(SIZES[scope]),world)):
        folder=root/f"rank-{rank:02d}"
        proof=read(folder/"PASS.json")
        path=folder/"views.npz"
        if (proof["status"]!="PASS" or proof["contract"]!=stamp or proof["indices"]!=indices.tolist()
                or proof["views_sha256"]!=identity(path)):
            raise ValueError("Changed individual rank receipt")
        data.append(load_arrays(path))
        proofs.append(proof)
    whole={k:np.concatenate([r[k] for r in data]) for k in data[0]}
    if whole["token"].tolist()!=[r["token"] for r in population(scope)]:
        raise ValueError("Independent VLA predictions missed the registered observations")
    if whole["score"].shape!=(SIZES[scope],2,1024):
        raise ValueError("Need all 1024 genuine native policy scores")
    path=root/"views.npz"
    pack(path,**whole)
    if scope=="TRAIN-fixture":
        publish(root/"panel.json",{"source_sha256":identity(DATA),"split":"TRAIN","tokens":whole["token"].tolist()})
    publish(root/"INFERENCE.json",{"status":"PASS","contract":stamp,"views_sha256":identity(path),"world":world,
            "full_replays":sum(r["base_full_replays"]+r["prior_full_replays"] for r in proofs),
            "seconds":monotonic()-start,"max_gpu_allocated":max(r["peak_gpu_allocated_bytes"] for r in proofs),
            "scoring_inputs_read":0})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",required=True,choices=SIZES)
    p.add_argument("--world",required=True,choices=(1,16),type=int)
    p.add_argument("--rank",type=int)
    a=p.parse_args()
    if (a.scope=="TRAIN-fixture")!=(a.world==1):
        p.error("Real 4-request / single-card fixture or full real 16-card population")
    if a.rank is None:
        launch(a.scope,a.world)
    else:
        work(a.scope,HOME/a.scope,a.rank,a.world)
