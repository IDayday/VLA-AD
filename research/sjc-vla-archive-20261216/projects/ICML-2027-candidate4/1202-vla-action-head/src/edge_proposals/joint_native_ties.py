"""Permute pairs of soft targets only inside exact joint native-return ties."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from native_ties import COPIES, ROOT, TASK, atomic, load_inputs, menu_names, path, read, recording_bootstrap, sha, targets, tokens_for, verify_grid, write

OUT = TASK / "runtime/edge-native-joint-ties"
CONTRACT = TASK / "research/edge-native-joint-tie.md"
ARMS = ("teacher", "permuted-pairs")


def exact_scores(bone,seed,tokens):
    versions = []
    for v, field in (("v1","score"),("v2","score_no_ec")):
        folder = ROOT / "fit" / ("native-"+v)
        report = read(folder/"complete.json")
        if sha(folder/"metrics.npy") != report["files_sha256"]["metrics.npy"]:
            raise ValueError("Native score tensor changed")
        offset = COPIES.index((bone,seed))*64
        names = np.load(folder/"candidate_ids.npy",mmap_mode="r")[:len(tokens),offset:offset+64]
        if (not np.array_equal(names,np.tile(menu_names()[offset:offset+64],(len(tokens),1)))
                or not np.array_equal(np.load(folder/"tokens.npy").astype(str)[:len(tokens)],tokens)):
            raise ValueError("Native return identities disagree")
        a = np.load(folder/"metrics.npy",mmap_mode="r")
        if a.dtype != np.float64:
            raise ValueError("This tie control requires the original FP64 returns")
        versions.append(a[:len(tokens),offset:offset+64,report["metric_names"].index(field)])
    return np.stack(versions,-1)


def joint_targets(native,soft,tokens,arm):
    teacher = targets(native,soft,tokens,"teacher-tie")
    output = teacher.copy()
    eligible_slots = 0
    effective_slots = 0
    for t, token in enumerate(tokens):
        _, groups, count = np.unique(native[t],axis=0,return_inverse=True,return_counts=True)
        eligible_slots += np.count_nonzero(count[groups]>1)
        key = int.from_bytes(hashlib.sha256(("pair-tie-271058-"+token).encode()).digest()[:8],"big")
        order = np.random.default_rng(key).permutation(64)
        for group in np.flatnonzero(count>1):
            indices = np.flatnonzero(groups==group)
            donor = order[groups[order]==group]
            output[t,indices] = teacher[t,donor]
        if not np.array_equal(teacher[t,np.lexsort(teacher[t].T)],output[t,np.lexsort(output[t].T)]):
            raise ValueError("Two-dimensional soft target multiset changed")
        effective_slots += np.any(output[t]!=teacher[t],axis=1).sum()
    return teacher if arm=="teacher" else output, {"eligible_slots":int(eligible_slots),"changed_slots":int(effective_slots),"slots":len(tokens)*64}


def fit(bone,seed,arm,smoke):
    x, _, soft, ids, gen, sources = load_inputs(bone,seed,smoke)
    actual = exact_scores(bone,seed,ids)
    labels, effect = joint_targets(actual,soft,ids,arm)
    dst = OUT / ("smoke" if smoke else "fits") / f"{bone}-{seed}" / arm
    meta = {"bone":bone,"seed":seed,"arm":arm,"rows":len(ids),"contract":sha(CONTRACT),"code":sha(Path(__file__)),
            "base":gen,"inputs":sources,"native_fp64":hashlib.sha256(actual.tobytes()).hexdigest(),
            "targets":hashlib.sha256(labels.tobytes()).hexdigest(),"scope":effect}
    proof=dst/"complete.json"
    if proof.exists():
        prior=read(proof)
        if prior["identity"]!=meta or sha(dst/"weights.pt")!=prior["weights_sha256"] or sha(dst/"choices.npz")!=prior["choices_sha256"]:
            raise ValueError("Frozen joint-tie run changed")
        return
    X = torch.tensor(np.array(x,copy=True),device="cuda")
    y = torch.tensor(labels,device="cuda",dtype=torch.float32)
    head = verify_grid(bone,seed)[0].value.to("cuda").requires_grad_(True).train()
    batch,epochs=min(64,len(ids)),2 if smoke else 12
    opt=torch.optim.AdamW(head.parameters(),lr=.00032,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(ids)+batch-1)//batch),eta_min=.000032)
    for epoch in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(ids))
        for i in range(0,len(ids),batch):
            ix=torch.as_tensor(order[i:i+batch],device="cuda")
            target=y[ix];logits=head(X[ix])
            objective=.30*F.binary_cross_entropy_with_logits(logits,target)
            objective-=.15*(F.softmax(target/.08,dim=1)*F.log_softmax(logits.sigmoid()/.08,dim=1)).sum(1).mean()
            opt.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            sched.step()
    state=head.cpu().eval()
    weights=dst/"weights.pt"
    atomic(weights,lambda stream:torch.save(state.state_dict(),stream))
    folder=path("confirm",bone,seed)
    cap=read(folder/"complete.json")
    if cap["weights_sha256"]!=gen or cap["latent_sha256"]!=sha(folder/"latent.npy") or cap["actions_sha256"]!=sha(folder/"actions.npz"):
        raise ValueError("Confirmation features use a different physical generator")
    n=8 if smoke else 1536
    with np.load(folder/"actions.npz") as z:roster=z["tokens"].astype(str)[:n]
    if not np.array_equal(roster,tokens_for("confirm")[:n]):
        raise ValueError("Wrong held-out roster")
    features=torch.from_numpy(np.load(folder/"latent.npy",mmap_mode="c")[:n])
    with torch.inference_mode():
        scores=torch.cat([state(a) for a in features.split(64)]).sigmoid().mean(-1)
    file=dst/"choices.npz"
    atomic(file,lambda stream:np.savez(stream,tokens=roster,slots=scores.argmax(1).numpy()))
    write(proof,{"identity":meta,"weights_sha256":sha(weights),"choices_sha256":sha(file)})


def grid():
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(devices))!=16 or torch.cuda.device_count()!=16 or socket.gethostname()!="dlch36bkb1sl1c3u-master-0":
        raise ValueError("Expected the allocated 16-card release-node worker")
    works=[(b,s,a) for b,s in COPIES for a in ARMS]
    def lane(item):
        i,(b,s,a)=item
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        subprocess.run([sys.executable,"-B",__file__,"fit","--bone",b,"--seed",str(s),"--arm",a],check=True,env=env)
    with ThreadPoolExecutor(len(works)) as pool:
        list(pool.map(lane,enumerate(works)))
    write(OUT/"fits/sealed.json",{"contract":sha(CONTRACT),"choices":{f"{b}.{s}.{a}":sha(OUT/"fits"/f"{b}-{s}"/a/"choices.npz") for b,s,a in works}})


def report():
    seal=read(OUT/"fits/sealed.json")
    ts=tokens_for("confirm")
    stat,n=recording_bootstrap(ts)
    result={}
    for v, field in (("v1","score"),("v2","score_no_ec")):
        folder=ROOT/"confirm-oracle"/v
        receipt=read(folder/"complete.json")
        if (sha(folder/"metrics.npy")!=receipt["files_sha256"]["metrics.npy"] or not np.array_equal(np.load(folder/"tokens.npy").astype(str),ts)
                or not np.array_equal(np.load(folder/"candidate_ids.npy"),np.tile(menu_names(),(len(ts),1)))):
            raise ValueError("Frozen-selection replay table changed")
        native=100*np.load(folder/"metrics.npy",mmap_mode="r")[:,:,receipt["metric_names"].index(field)]
        result[v]={}
        for b in ("release","sft-g2"):
            policy={};slots={}
            for a in ARMS:
                rows=[];ix=[]
                for i,(bone,s) in enumerate(COPIES):
                    if bone!=b:continue
                    file=OUT/"fits"/f"{b}-{s}"/a/"choices.npz"
                    if sha(file)!=seal["choices"][f"{b}.{s}.{a}"]:raise ValueError("Frozen policy choices changed")
                    with np.load(file) as z:
                        if not np.array_equal(z["tokens"],ts):raise ValueError("Policy answered different scenes")
                        choice=z["slots"]
                    rows.append(native[np.arange(len(ts)),64*i+choice]);ix.append(choice)
                policy[a]=np.stack(rows);slots[a]=np.stack(ix)
            result[v][b]={"scores":{a:y.mean(1).tolist() for a,y in policy.items()},
                          "teacher_minus_permuted_pairs":stat((policy["teacher"]-policy["permuted-pairs"]).mean(0)),
                          "choices_changed_fraction":float(np.mean(slots["teacher"]!=slots["permuted-pairs"]))}
    write(OUT/"confirm.json",{"rows":len(ts),"recordings":n,"seal":sha(OUT/"fits/sealed.json"),"results":result,
          "positive_gate":any(all(result[v][b]["teacher_minus_permuted_pairs"]["ci95"][0]>0 for v in ("v1","v2")) for b in ("release","sft-g2"))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("smoke","fit","grid","report"));p.add_argument("--bone",default="release",choices=("release","sft-g2"))
    p.add_argument("--seed",type=int,choices=(271011,271012),default=271011);p.add_argument("--arm",choices=ARMS,default="teacher")
    a=p.parse_args();torch.set_num_threads(1)
    if a.phase=="fit":fit(a.bone,a.seed,a.arm,False)
    elif a.phase=="smoke":
        for arm in ARMS:fit("release",271011,arm,True)
        write(OUT/"smoke/complete.json",{"contract":sha(CONTRACT),"arms":ARMS,"rows":8})
    elif a.phase=="grid":grid()
    else:report()
