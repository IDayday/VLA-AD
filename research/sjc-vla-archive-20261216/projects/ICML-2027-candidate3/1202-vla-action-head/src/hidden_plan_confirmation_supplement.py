"""Same-menu two-member fusions and original validation-selected direct value controls."""

import argparse
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

from agentinput_credit import INPUT
from credit_inertia import identity, publish, read
from credit_inertia_agentinput import prefix_states
from credit_inertia_agentinput_export import load_arrays, pack
from hidden_plan_assess import RUN as PLAN_MODELS
from hidden_plan_confirmation import CORE, EXTRA, LOCK, MODES, N, ROOT, SCOPE, SEEDS
from hidden_plan_train import Head, STRENGTH
from hidden_value_assess import RUN as VALUE_MODELS, OUT as VALUE_EVIDENCE
from hidden_value_control import ValueHead, predict as original_value
from policy_credit_train import motion_features
from tracking_geometry import load_vocabulary
from vlm_prefix import observations


VALUE_LOCK=VALUE_EVIDENCE/"selection.json"


def checkpoint(net_type,directory,device):
    import torch

    weights=directory/"head.pt"
    receipt=read(directory/"PASS.json")
    if receipt["status"]!="PASS" or identity(weights)!=receipt["weights_sha"]:
        raise ValueError(f"Changed frozen equal-capacity checkpoints {directory.name}")
    net=net_type().to(device).eval()
    net.load_state_dict(torch.load(weights,weights_only=False,map_location="cpu")["model"])
    return net


def work(scope,rank,fixture=False):
    import torch
    from types import SimpleNamespace

    root=INPUT/scope/"current"/f"rank-{rank:02d}"
    meta=read(root/"PASS.json")
    if meta["status"]!="PASS" or meta["menu_sha256"]!=identity(root/"menu.npz"):
        raise ValueError("The official one-vision current packet is not accepted")
    original=load_arrays(root/"menu.npz")
    with np.load(root/"observed.npz",allow_pickle=False) as observed:
        np.testing.assert_array_equal(original["token"],observed["token"])
        typed_local=observed["local"]
    tokens,index,ids,base=[original[x] for x in ("token","indices","ids","base")]
    dev=torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    feature=torch.as_tensor(np.load(root/"features.npy",mmap_mode="c"),device=dev)
    ids_gpu=torch.as_tensor(ids.astype(np.int64),device=dev)
    motion=torch.as_tensor(motion_features(),device=dev)
    ego=torch.as_tensor(np.stack([observations(prefix_states(x))[2] for x in typed_local]),device=dev)
    current_geometry=motion[ids_gpu]
    alpha=read(LOCK)["choices"]
    frozen=read(VALUE_LOCK)
    if frozen["strong"]!={"single":"teacher/direct","-ensemble":"self-factor/factor-ensemble"} or (
            frozen["status"]!="PASS" or frozen["grid"]!=identity(VALUE_MODELS/"PASS.json")):
        raise ValueError("Expected the originally selected direct/factor value controls")
    ref=load_arrays(ROOT/"evidence/hidden-plan-deploy-dsw/rank-00.npz" if fixture else CORE/f"rank-{rank:02d}.npz")
    np.testing.assert_array_equal(ref["token"],tokens)
    comparisons={}

    @torch.inference_mode()
    def forward(net):
        values=[]
        for start in range(0,len(ids),64):
            part=slice(start,start+64)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=net(feature[part],current_geometry[part],ego[part])
            values.append(z.sigmoid().cpu().numpy())
        return np.concatenate(values)

    def decide(score):
        return ids[np.arange(len(ids)),score.argmax(1)]

    for mode in MODES:
        all_member=[]
        for seed in SEEDS:
            s=forward(checkpoint(Head,PLAN_MODELS/f"{mode}-s{seed}",dev))
            all_member.append(s)
            np.testing.assert_array_equal(decide(base+STRENGTH*alpha[mode]["alpha"]*s),ref[f"{mode}-s{seed}"])
        pri=STRENGTH*alpha[mode+"-ensemble"]["alpha"]
        np.testing.assert_array_equal(decide(base+pri*np.mean(all_member,axis=0)),ref[f"{mode}-ensemble"])
        for i,j in combinations(range(3),2):
            comparisons[f"student-{mode}-pair-{SEEDS[i]}-{SEEDS[j]}"]=decide(base+pri*np.mean(
                [all_member[i],all_member[j]],axis=0))
    for mode,field in (("teacher","direct"),("self-factor","factor")):
        modes=[]
        for seed in SEEDS:
            net=checkpoint(ValueHead,VALUE_MODELS/f"{mode}-s{seed}",dev)
            raw=forward(net)
            s=raw[:,:,2] if field=="direct" else .875*raw[:,:,0]+.125*raw[:,:,1]
            if fixture:
                obs=SimpleNamespace(feature=feature,motion=motion,ids=ids_gpu)
                reference=original_value(net,obs,ego,torch.arange(len(tokens),device=dev)).cpu().numpy()
                np.testing.assert_array_equal(s[:4],reference[:4,:,0 if field=="direct" else 1])
            delta=s-base
            modes.append(delta)
            if mode=="teacher":
                key=f"student-teacher-direct-s{seed}"
                comparisons[key]=decide(base+frozen["choices"]["teacher/direct"]["alpha"]*delta)
        key="student-teacher-direct-ensemble" if mode=="teacher" else "student-val-strong-ensemble"
        strength=frozen["choices"][f"{mode}/{field}-ensemble"]["alpha"]
        comparisons[key]=decide(base+strength*np.mean(modes,axis=0))
    target=EXTRA/("DSW" if fixture else "")
    target.mkdir(parents=True,exist_ok=True)
    output=target/f"rank-{rank:02d}.npz"
    if fixture:
        tokens=tokens[:4]
        index=index[:4]
        comparisons={k:v[:4] for k,v in comparisons.items()}
    pack(output,token=tokens,index=index,**comparisons)
    publish(output.with_suffix(".json"),{"status":"PASS","rows":len(tokens),"data_sha256":identity(output),
                "source_sha256":identity(root/"PASS.json"),"selection_sha256":identity(LOCK),
                "value_selection_sha256":identity(VALUE_LOCK),"policies":len(comparisons)})


def launch():
    cards=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(cards)!=16 or len(set(cards))!=16:
        raise ValueError("Need actual 16-card confirmation")
    extra=read(EXTRA/"DSW/rank-00.json")
    if (extra["status"],extra["rows"],extra["policies"])!=("PASS",4,14):
        raise ValueError("The independent same-batch four-request control check is absent")
    started=monotonic()
    jobs=[]
    for rank,slot in enumerate(cards):
        log=(EXTRA/f"rank-{rank:02d}.log").open("w")
        proc=subprocess.Popen([sys.executable,"-B","-u",__file__,"--rank",str(rank)],stdout=log,
                              stderr=subprocess.STDOUT,env={**os.environ,"CUDA_VISIBLE_DEVICES":slot})
        jobs.append((proc,log))
    broken=[]
    for rank,(proc,log) in enumerate(jobs):
        result=proc.wait()
        log.close()
        if result:
            broken.append(rank)
    if broken:
        raise RuntimeError(f"Failed actual student comparison ranks: {broken}")
    data=[]
    for rank in range(16):
        p=EXTRA/f"rank-{rank:02d}.npz"
        proof=read(p.with_suffix(".json"))
        if proof["status"]!="PASS" or proof["data_sha256"]!=identity(p) or proof["selection_sha256"]!=identity(LOCK) or (
                proof["value_selection_sha256"]!=identity(VALUE_LOCK)):
            raise ValueError("Changed unsealed supplemental inference")
        data.append(load_arrays(p))
    whole={k:np.concatenate([r[k] for r in data]) for k in data[0]}
    tok=whole.pop("token")
    idx=whole.pop("index")
    if len(tok)!=N or len(whole)!=14 or not np.array_equal(idx,np.arange(N)):
        raise ValueError("Additional arms lost official coverage")
    reference=load_arrays(INPUT/SCOPE/"current/menu.npz")
    np.testing.assert_array_equal(tok,reference["token"])
    vocab=load_vocabulary()
    policies=[]
    for key,ids in whole.items():
        if not (reference["ids"]==ids[:,None]).any(1).all():
            raise ValueError("A supplemental policy escaped the same original K64")
        path=EXTRA/(key+".npz")
        pack(path,token=tok,action_id=ids,poses=vocab[ids],interval=.1)
        policies.append({"name":key,"path":str(path),"interval":.1})
    publish(EXTRA/"POLICIES.json",{"policies":policies})
    publish(EXTRA/"PASS.json",{"status":"PASS","rows":N,"policies":len(policies),"seconds":monotonic()-started})
    publish(EXTRA/"ENGINEERING-PASS.json",{"status":"PASS","rows":N,"scored_policies":len(policies),
              "dsw_rows":4,"dlc_same_menu_rows":N,"value_selection_sha256":identity(VALUE_LOCK),
              "policy_sha256":identity(EXTRA/"POLICIES.json"),"scoring_read":0})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--rank",type=int)
    a=p.parse_args()
    if a.fixture:
        work("TUNE-dev",0,True)
    elif a.rank is None:
        launch()
    else:
        work(SCOPE,a.rank)
