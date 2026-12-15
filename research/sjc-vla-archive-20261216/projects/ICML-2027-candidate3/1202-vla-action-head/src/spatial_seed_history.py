"""Export the fixed, independent seed menus on the official four-frame request."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np

from credit_inertia import DATA, DEV, SPECS, TASK, identity, publish, read
from credit_inertia_agentinput import model_inputs
from credit_inertia_agentinput_export import load_arrays, load_request, pack, requests


OUT=TASK/"cache/spatial-seed-history-v1"
NOTE=TASK/"notes/spatial-seed-history-contract.md"
NOTE_SHA="2ffbad3cf3da92f3a7ee701674e13a694a40f36292266aadf27755b9581b7a52"
SEEDS=(1202,1203,1204)
ARMS=(("base",0.),("request",.005),("request",.01),("online",.01),("online",.04))
PANEL_SIZES={"TRAIN-fixture":4,"TRAIN-audit":128,"TUNE-dev":1577,"TUNE-confirmation":15859,
             "TEST":12146,"NAVHARD":5912}


def name(seed,mode,beta):
    return f"s{seed}-{mode}-{int(round(beta*10000)):04d}"


def panel(scope):
    if scope!="TRAIN-fixture":
        rows=requests(scope)
    else:
        rows=[]
        used=set()
        for row in requests("TRAIN-audit"):
            if row["log_name"] not in used:
                used.add(row["log_name"])
                rows.append(row)
            if len(rows)==4:
                break
    if len(rows)!=PANEL_SIZES[scope]:
        raise ValueError("Different official registered population")
    return rows


def contract(scope):
    if identity(NOTE)!=NOTE_SHA:
        raise ValueError("The three-seed protocol changed")
    tokens=hashlib.sha256("\n".join(r["token"] for r in panel(scope)).encode()).hexdigest()
    return {"scope":scope,"protocol_sha256":NOTE_SHA,"spec_sha256":identity(SPECS),"token_sha256":tokens,
            "seeds":list(SEEDS),"arms":[list(x) for x in ARMS],"rows":PANEL_SIZES[scope]}


def member_values(policy,frame,aux,audit):
    import torch
    from torch.nn.functional import log_softmax
    from action_head import utility_labels

    member,=policy.heads
    slots,summary,coarse=member.scene(frame,aux)
    ids=member.shortlist(member.coarse_value(coarse,policy.prior),aux,64)
    fine=member.fine_scores(slots,summary,aux,ids).float().sigmoid()
    utility=utility_labels(fine[:,:,:8]) if member.cfg.loss=="factorized" else fine[:,:,8:]
    cheap=coarse[:,:,1:].float().sigmoid().mean(-1).gather(1,ids)
    prior=log_softmax(coarse[:,:,0].float(),dim=1).gather(1,ids)
    score=.75*utility.mean(-1)+.25*cheap+policy.prior*prior
    chosen=ids.gather(1,score.argmax(1,keepdim=True))[:,0]
    if audit:
        original=torch.Tensor.argmax
        scores=[]

        def record(array,*args,**kwargs):
            if tuple(array.shape)==(len(aux),64):
                scores.append(array.detach().clone())
            return original(array,*args,**kwargs)

        with patch.object(torch.Tensor,"argmax",new=record):
            winner,menu=policy.decide(frame,aux)
        if len(scores)!=1:
            raise ValueError("Unable to capture the exact ordering logits from the original single-member interface")
        torch.testing.assert_close(scores[0],score,atol=0,rtol=0)
        torch.testing.assert_close(winner,chosen,atol=0,rtol=0)
        torch.testing.assert_close(menu,ids,atol=0,rtol=0)
    return ids,score,chosen


def one(rank,world,scope):
    sys.path.insert(0,str(TASK/"cache/vlm-deps"))
    import torch
    from spatial_vlm import SpatialEncoder
    from spatial_vlm_formal import FrozenSpatialPolicy
    from spatial_vlm_head import SpatialFrame
    from tracking_geometry import activate_runtime
    from vlm_prefix import ReCogDrivePrefix, configure_runtime

    began=monotonic()
    root=OUT/scope/f"rank-{rank:02d}"
    root.mkdir(parents=True,exist_ok=True)
    activate_runtime("v2.2",root/"native-runtime")
    configure_runtime(root/"vlm-runtime")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if torch.cuda.device_count()!=1:
        raise ValueError("Each rank needs one real card")
    device=torch.device("cuda:0")
    rows=panel(scope)
    indices=np.array_split(np.arange(len(rows)),world)[rank]
    spec=read(SPECS)
    models=[FrozenSpatialPolicy(next(p for p in spec["policies"] if p["name"]==f"spatial_vlm-projected-s{seed}"),device)
            for seed in SEEDS]
    for seed,model in zip(SEEDS,models,strict=True):
        if len(model.heads)!=1 or model.spec["members"][0]["seed"]!=seed:
            raise ValueError("Shared request must use three independent single members")
    language=ReCogDrivePrefix("cuda:0")
    vision=SpatialEncoder("cuda:0")
    encodes=0

    def encoded(entries):
        nonlocal encodes
        data=[]
        for view in entries:
            out=language.encode(view.rgb,view.history)
            visual,_=vision.encode(view.rgb)
            encodes+=1
            data.append((out["prefix"],visual,view.calibration,out["aux"]))
        p,g,c,a=[torch.as_tensor(np.stack(component),device=device) for component in zip(*data,strict=True)]
        return SpatialFrame(p,g,c),a

    menus,scores,actions,priors,locals_=[],[],[],[],[]
    audits=0
    for start in range(0,len(indices),16):
        ix=indices[start:start+16]
        now,before,positions=[],[],[]
        for i in ix:
            typed,_=load_request(rows[i])
            current,old,states=model_inputs(typed)
            now.append(current)
            locals_.append(states)
            if old is not None:
                positions.append(len(now)-1)
                before.append(old)
        frame,aux=encoded(now)
        past=encoded(before) if before else None
        previous=np.full((len(now),len(SEEDS)),-1,np.int16)
        verified=scope in ("TRAIN-fixture","TRAIN-audit")
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            full=[member_values(m,frame,aux,verified) for m in models]
            audits+=verified*len(now)*len(models)
            for j,m in enumerate(models):
                if before:
                    if verified:
                        prev=member_values(m,*past,True)[-1]
                        audits+=len(before)
                    else:
                        prev,_=m.decide(*past)
                    previous[positions,j]=prev.cpu().numpy()
        menus.append(torch.stack([r[0] for r in full],dim=1).cpu().numpy().astype(np.int16))
        scores.append(torch.stack([r[1] for r in full],dim=1).cpu().numpy())
        actions.append(torch.stack([r[2] for r in full],dim=1).cpu().numpy().astype(np.int16))
        priors.append(previous)
    out=root/"requests.npz"
    pack(out,token=np.array([rows[i]["token"] for i in indices]),index=indices,menu=np.concatenate(menus),
         score=np.concatenate(scores),chosen=np.concatenate(actions),prior_id=np.concatenate(priors),local=np.stack(locals_))
    publish(root/"PASS.json",{"status":"PASS","contract":contract(scope),"rank":rank,"indices":indices.tolist(),
           "requests_sha":identity(out),"exact_single_member_replays":audits,"shared_image_encodes":encodes,
           "peak_gpu_allocated":torch.cuda.max_memory_allocated(),"seconds":monotonic()-began})


def launch(scope,world):
    root=OUT/scope
    root.mkdir(parents=True,exist_ok=True)
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    if len(devices)!=world or len(set(devices))!=world:
        raise ValueError("Expected actual local or full-node assigned cards")
    began=monotonic()
    jobs=[]
    for rank,slot in enumerate(devices):
        log=(root/f"rank-{rank:02d}.log").open("w")
        cmd=[sys.executable,"-B","-u",__file__,"--scope",scope,"--world",str(world),"--rank",str(rank)]
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"CUDA_VISIBLE_DEVICES":slot})
        jobs.append((proc,log))
    failures=[]
    for rank,(proc,log) in enumerate(jobs):
        code=proc.wait()
        log.close()
        if code:
            failures.append(rank)
    if failures:
        raise RuntimeError(f"Independent seed ranks failed: {failures}")
    stamp=contract(scope)
    parts=[]
    proofs=[]
    for rank,ix in enumerate(np.array_split(np.arange(PANEL_SIZES[scope]),world)):
        folder=root/f"rank-{rank:02d}"
        proof=read(folder/"PASS.json")
        path=folder/"requests.npz"
        if (proof["status"]!="PASS" or proof["contract"]!=stamp or proof["indices"]!=ix.tolist()
                or proof["requests_sha"]!=identity(path)):
            raise ValueError("Incomplete frozen seed scope")
        parts.append(load_arrays(path))
        proofs.append(proof)
    combined={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
    expected=panel(scope)
    if (combined["token"].tolist()!=[r["token"] for r in expected] or combined["menu"].shape!=(len(expected),3,64)
            or not np.array_equal(np.take_along_axis(combined["menu"],combined["score"].argmax(-1)[...,None],-1)[...,0],
                                  combined["chosen"])):
        raise ValueError("Original independent winners escaped their menus")
    out=root/"requests.npz"
    pack(out,**combined)
    if scope in ("TRAIN-fixture","TRAIN-audit"):
        publish(root/"panel.json",{"split":"TRAIN","source_sha256":identity(DATA),"tokens":combined["token"].tolist()})
    publish(root/"INFERENCE.json",{"status":"PASS","contract":stamp,"world":world,"sha256":identity(out),
           "single_member_replays":sum(r["exact_single_member_replays"] for r in proofs),
           "image_encodes":sum(r["shared_image_encodes"] for r in proofs),"scores_opened":0,"seconds":monotonic()-began})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",required=True,choices=PANEL_SIZES)
    p.add_argument("--world",required=True,choices=(1,16),type=int)
    p.add_argument("--rank",type=int)
    a=p.parse_args()
    if (a.scope=="TRAIN-fixture")!=(a.world==1):
        p.error("Use the DSW four logged requests on one card or the bound full node")
    if a.rank is None:
        launch(a.scope,a.world)
    else:
        one(a.rank,a.world,a.scope)
