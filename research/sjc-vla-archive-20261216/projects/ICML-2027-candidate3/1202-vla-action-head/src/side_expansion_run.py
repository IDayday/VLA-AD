"""Use the frozen side-read architecture, fitting objective and validation procedure at full TRAIN scale."""

import argparse
import os
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np

from credit_inertia import publish, read
from credit_inertia_agentinput_export import load_arrays, pack
from residual_panel import ROOT, sha
from side_expansion_data import FIT, OBS, ORIGINAL, OUT, PLAN, SPLITS, ExpandedObserved, admit
from side_expansion_native import ExpandedTruth


SELECTION=OUT/"selection.json"
CONFIRM=ROOT/"evidence/native/tune-panels/confirmation.json"
NATIVE=ROOT/"evidence/native/side-camera-full-v1"


def fit(rank):
    admit()
    import side_training as original

    original.BASE=OUT
    original.Observed=ExpandedObserved
    original.Truth=ExpandedTruth
    original.fit(SimpleNamespace(rank=rank,out=FIT,fixture=False,epochs=32,batch=96))


def fit_accepted():
    from side_training import GRID

    wanted=read(PLAN)
    references={}
    for mode,seed in GRID:
        folder=FIT/f"{mode}-s{seed}"
        proof=read(folder/"PASS.json")
        identity=proof["identity"]
        if (proof["status"]!="PASS" or (identity["nfit"],identity["epochs"],identity["batch"])!=(63089,32,96)
                or proof["weights_sha"]!=sha(folder/"head.pt") or proof["pred_sha"]!=sha(folder/"evaluation.npz")):
            raise ValueError("One actual equal-budget paired fit is missing or has changed")
        forecast=load_arrays(folder/"evaluation.npz")
        if forecast["token"].tolist()!=wanted["val"]+wanted["hold"] or forecast["delta"].shape!=(6144,64):
            raise ValueError("A fit changed original validation or holdout membership")
        references[f"{mode}-s{seed}"]=sha(folder/"PASS.json")
    publish(FIT/"PASS.json",{"status":"PASS","ranks":16,"sources":references,"plan_sha256":sha(PLAN)})


def select():
    admit()
    import side_evaluate as original
    from policy_credit_assess import ground

    position={t:i for i,t in enumerate(read(PLAN)["tokens"])}

    def adjusted(role):
        report=ground(role)
        report["index"]=np.array([position[t] for t in report["token"]])
        return report

    original.FIT=FIT
    original.SEL=SELECTION
    original.BASE=OUT
    original.ground=adjusted
    original.selection()
    report=read(SELECTION)
    hold=read(SELECTION.with_name("hold.json"))
    if report["status"]!="PASS" or report["fits"]!=sha(FIT/"PASS.json") or hold["selection"]!=sha(SELECTION):
        raise ValueError("Frozen validation selection or fixed hold assessing changed")
    publish(OUT/"SELECTION-PASS.json",{"status":"PASS","validation":2048,"hold":4096,
                  "selection_sha256":sha(SELECTION),"held_sha256":sha(SELECTION.with_name("hold.json"))})


def per_rank(scope,rank):
    admit()
    import torch

    from policy_credit_train import Observed
    from side_readout import CameraBank, SideHead
    from side_training import GRID, estimate

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    mode,seed=GRID[rank]
    split,size=SPLITS[scope]
    device=torch.device("cuda:0")
    if torch.cuda.device_count()!=1:
        raise ValueError("Expected one actual GPU on isolated rank")
    obs=Observed(ORIGINAL/scope,device)
    if len(obs.tokens)!=size:
        raise ValueError("Formal auxiliary features lost registered population")
    camera=CameraBank(split,obs.tokens,device,mode)
    checkpoint=FIT/f"{mode}-s{seed}"
    weights=checkpoint/"head.pt"
    proof=read(checkpoint/"PASS.json")
    if proof["weights_sha"]!=sha(weights):
        raise ValueError("The frozen extension weights changed before target predictions")
    head=SideHead().to(device)
    head.load_state_dict(torch.load(weights,map_location="cpu",weights_only=False)["model"])
    out=OUT/scope/f"rank-{rank:02d}.npz"
    delta=estimate(head,obs,camera,np.arange(len(obs.tokens)),device)
    pack(out,token=obs.tokens,delta=delta)
    publish(out.with_suffix(".json"),{"status":"PASS","weights_sha256":sha(weights),"camera_sha256":camera.proof,
                                     "predictor_sha256":sha(out),"rows":len(obs.tokens),"rank":rank})


def merge_predictions(scope):
    from policy_credit_assess import actions
    from side_readout import MODES, SEEDS
    from side_training import GRID
    from tracking_geometry import load_vocabulary

    root=OUT/scope
    split,size=SPLITS[scope]
    selection=read(SELECTION)["choices"]
    model=ORIGINAL/scope
    menu=load_arrays(model/"menu.npz")
    tokens,base,ids=menu["token"],menu["base"],menu["ids"]
    policies=[]
    words=load_vocabulary()
    if len(tokens)!=size or read(OUT/"SELECTION-PASS.json")["selection_sha256"]!=sha(SELECTION):
        raise ValueError("Frozen validation choice or exact target request is absent")

    def save(name,slots):
        path=root/(name+".npz")
        chosen=ids[np.arange(len(ids)),slots]
        pack(path,token=tokens,action_id=chosen,poses=words[chosen],interval=.1)
        policies.append({"name":name,"path":str(path),"interval":.1,"sha256":sha(path)})

    save("side-full-base",base.argmax(1))
    for mode in MODES:
        values=[]
        for seed in SEEDS:
            r=GRID.index((mode,seed))
            file=root/f"rank-{r:02d}.npz"
            entry=read(file.with_suffix(".json"))
            predictions=load_arrays(file)
            if (entry["status"]!="PASS" or entry["predictor_sha256"]!=sha(file) or
                    predictions["delta"].shape!=(size,64) or not np.array_equal(predictions["token"],tokens)):
                raise ValueError("Formal auxiliary predictions failed per-rank identity")
            values.append(predictions["delta"])
        arr=np.stack(values)
        for seed,slots in zip(SEEDS,actions(base,arr,selection[mode]["alpha"],False),strict=True):
            save(f"side-full-{mode}-s{seed}",slots)
        save(f"side-full-{mode}-ensemble",actions(base,arr,selection[mode+"-ensemble"]["alpha"],True)[0])
    if len(policies)!=21:
        raise ValueError("Four independent seeds and a fixed ensemble for every auxiliary mode are required")
    publish(root/"POLICIES.json",{"policies":policies})
    publish(root/"PASS.json",{"status":"PASS","scope":scope,"split":split,"rows":size,"policies":21,
                             "predictions_sha256":sha(root/"POLICIES.json"),"selection_sha256":sha(SELECTION),
                             "score_access":"none"})


def launch(phase,scope):
    admit()
    begin=monotonic()
    dest=FIT if phase=="fit" else OUT/scope
    dest.mkdir(parents=True,exist_ok=True)
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError("Real four-seed matched training or prediction uses the full bound node")
    commands=[]
    for rank,slot in enumerate(devices):
        log=(dest/f"worker-{rank:02d}.log").open("a")
        cmd=[sys.executable,"-B","-u",__file__,phase,"--rank",str(rank)]
        if scope is not None:
            cmd+=["--scope",scope]
        commands.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                        env={**os.environ,"CUDA_VISIBLE_DEVICES":slot}),log))
    failures=[]
    for rank,(proc,log) in enumerate(commands):
        code=proc.wait()
        log.close()
        if code:
            failures.append(rank)
    if failures:
        raise RuntimeError(f"Actual expanded {phase} ranks did not complete: {failures}")
    if phase=="fit":
        fit_accepted()
    else:
        merge_predictions(scope)
    print(phase,scope,round(monotonic()-begin,2),"seconds",flush=True)


def native(scope):
    admit()
    root=OUT/scope
    split,size=SPLITS[scope]
    registered=read(root/"PASS.json")
    if (registered["status"],registered["rows"],registered["predictions_sha256"])!=(
            "PASS",size,sha(root/"POLICIES.json")):
        raise ValueError("Only complete frozen predictions may begin native evaluation")
    versions=["v2.2"] if split=="NAVHARD" else ["v1.1","v2.2"]
    target=NATIVE/scope
    args=[sys.executable,"-B","-u",str(ROOT/"src/eval_run.py"),"--split",split,
          "--predictions",str(root/"POLICIES.json"),"--out",str(target),
          "--workers","27","--shards","2","--versions",*versions]
    if split=="TUNE":
        args+=["--panel",str(CONFIRM)]
    subprocess.run(args,check=True)
    r=read(target/"PASS.json")
    if r["status"]!="PASS" or r["versions"]!={v:{"tokens":size,"policies":21} for v in versions}:
        raise ValueError("Incomplete formal native coverage")
    groups=None
    if split=="NAVHARD":
        verification=read(target/"v2.2/summary.json")["policies"]
        if len(verification)!=21 or any(row["mapping_groups"]!=225 for row in verification.values()):
            raise ValueError("Missing official reactive two-stage groups")
        groups=225
    publish(target/"COVERAGE.json",{"status":"PASS","scope":scope,"versions":r["versions"],"groups":groups,
             "frozen_predictions_sha256":registered["predictions_sha256"],"score_access":"coverage-only"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","select","predict","native"))
    p.add_argument("--scope",choices=SPLITS)
    p.add_argument("--rank",type=int)
    a=p.parse_args()
    if a.phase in ("predict","native") and a.scope is None:
        p.error("Select an explicit final population")
    if a.phase=="select":
        select()
    elif a.phase=="native":
        native(a.scope)
    elif a.rank is None:
        launch(a.phase,a.scope)
    elif a.phase=="fit":
        fit(a.rank)
    else:
        per_rank(a.scope,a.rank)
