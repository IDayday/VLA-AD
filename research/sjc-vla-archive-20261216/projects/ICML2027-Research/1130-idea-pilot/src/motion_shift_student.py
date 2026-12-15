"""Run source-frozen, single-world driving choices on a genuinely new gap and speed panel."""
import argparse
from pathlib import Path
import time
import joblib
import numpy as np
from feedback_data import TASK,save_arrays,save_json
from motion_clearance import OUT as RANGE
from motion_certificate_student import OUT as STUDENT
from motion_clearance_eval import file_hash
from motion_evidence import ci_factory
from motion_metric_readout import optics
from motion_observed import read,ego_features

INPUT=TASK/"inputs/world-gap-shift"
BOARD=TASK/"results/world-gap-shift"
OUT=TASK/"results/motion-shift-deployment"


def rgb_current(tr):
    if not tr["found"]:return np.array([0,35.,0,0,0,0])
    b=np.array(tr["focal_box"])
    return np.r_[1.,np.clip(tr["depth_m"][-1],0,80),(b[0]+b[2])/1600,(b[1]+b[3])/900,
                 (b[2]-b[0])/800,(b[3]-b[1])/450]


def model_suite():
    models=joblib.load(RANGE/"ssdlite/dev.joblib")
    for fam in ("all","without_il"):
        trained=joblib.load(STUDENT/"models"/fam/"dev.joblib")
        models.update({fam+"_"+k:v for k,v in trained.items()})
    models["geometry_supervised"]=joblib.load(TASK/"results/motion-privileged-teacher/dev.joblib")
    return models


def freeze(wait):
    inputs=INPUT/"manifest.json";features=BOARD/"blind-features.json";lock=BOARD/"blind-features-lock.json"
    cases=read(inputs)["cases"]
    files=[features,lock,TASK/"results/motion-privileged-teacher/dev.joblib",
           *[TASK/"results/motion-template/ssdlite"/(c["id"]+".json") for c in cases]]
    while not all(f.is_file() for f in files):
        if not wait:raise FileNotFoundError("Input-only deployment observations pending")
        time.sleep(10)
    feat=read(features)
    if read(lock)["features_sha256"]!=file_hash(features):raise ValueError("Input-only menu changed")
    byid={}
    for row in feat["rows"]:byid.setdefault(row["id"],{})[row["name"]]=row
    cases=[c for c in cases if c["id"] in byid]
    src_groups=set(read(STUDENT/"models/all/dev.json")["source_groups"])
    if src_groups & {c["group"] for c in cases}:raise ValueError("Source and new-board reconstructions overlap")
    models=model_suite()
    menus={**feat["menu_order"],"native5":[*feat["menu_order"]["il3"],*feat["menu_order"]["rl2"]]}
    risks={}
    names=list(byid[cases[0]["id"]])
    for i,c in enumerate(cases):
        ident=c["id"];items=byid[ident]
        if set(items)!=set(names):raise ValueError("Nonuniform candidate roster")
        paths=np.stack([items[k]["local_xy_yaw_17"] for k in names])
        same=ego_features(c)
        det=read(TASK/"results/world-ssdlite/motion"/(ident+".json"))["worlds"]
        tex=read(TASK/"results/motion-template/ssdlite"/(ident+".json"))["worlds"]
        for j,w in enumerate(("slow","fast")):
            row=tex[w];tr=det[w]["track"];x=np.r_[same,rgb_current(tr)]
            v=optics(row)[1] if row["present"] and sum(row["valid"])>=2 else (
                tr["speed_quadratic_mps"] if tr["found"] else x[0])
            vel=np.clip(np.clip(v,0,30)+np.array([-1.5,0,1.5]),0,30)
            for name,model in models.items():
                if name not in risks:risks[name]=np.empty((len(cases),2,len(paths)))
                risks[name][i,j]=np.array([.2,.6,.2])@model.risk(x,paths,vel)
    id_=np.array([c["id"] for c in cases]);groups=np.array([c["group"] for c in cases])
    dist=np.stack([[byid[k][name]["nominal_metres"] for name in names] for k in id_])
    choices={}
    for menu,items in menus.items():
        indices=np.array([names.index(n) for n in items]);d=dist[:,indices]
        for k,risk in risks.items():
            choices[menu+"__"+k]=np.argmax((1-risk[:,:,indices])*d[:,None,:],axis=2)
    out=OUT/"choices.npz"
    save_arrays(out,id=id_,group=groups,fold=np.asarray([c["fold"] for c in cases]),names=np.array(names),nominal=dist,
                **choices,**{"risk__"+k:v for k,v in risks.items()})
    save_json(OUT/"choices-lock.json",{"choices_sha256":file_hash(out),"features_sha256":file_hash(features),
            "source_models":{k:file_hash(p) for k,p in {"range":RANGE/"ssdlite/dev.joblib",
                "student_all":STUDENT/"models/all/dev.joblib","student_without_il":STUDENT/"models/without_il/dev.joblib",
                "geometry_supervised":TASK/"results/motion-privileged-teacher/dev.joblib"}.items()},
            "entrypoint_sha256":file_hash(__file__),"included":len(cases),"frozen":len(read(inputs)["cases"]),
            "unseen_groups":len(set(groups)),"menus":menus,"target_feedback_used":False})
    print("New temporal, distance and keyframe panel choices locked",len(cases),flush=True)


def score():
    lock=read(OUT/"choices-lock.json");f=OUT/"choices.npz"
    if lock["choices_sha256"]!=file_hash(f):raise ValueError("New-board decisions changed")
    with np.load(f) as arr:data={k:arr[k] for k in arr.files}
    new=read(BOARD/"private-labels.json")
    if lock["features_sha256"]!=new["features_sha256"]:raise ValueError("Changed menu")
    target={r["id"]:r["foreground_contact"] for r in new["rows"]}
    src_names=new["action_order"]
    reorder=np.array([src_names.index(n) for n in data["names"]])
    hits=np.stack([target[k] for k in data["id"]])[:,:,reorder]
    output={}
    for menu,names in lock["menus"].items():
        ids=np.array([data["names"].tolist().index(n) for n in names])
        y=hits[:,:,ids];d=data["nominal"][:,ids];reward=(~y)*d[:,None,:]
        scores=100*reward/d.max(1)[:,None,None];metrics={}
        for key,choices in data.items():
            if not key.startswith(menu+"__"):continue
            name=key.split("__",1)[1]
            p=data["risk__"+name][:,:,ids];idx=(np.arange(len(p))[:,None],np.arange(2)[None,:],choices)
            metrics[name]=np.stack((scores[idx].mean(1),reward[idx].mean(1),y[idx].mean(1),((y-p)**2).mean((1,2))),axis=1)
        for fam in ("all","without_il"):
            metrics[fam+"_random_mean"]=np.stack([metrics[fam+f"_random{i}"] for i in range(8)]).mean(0)
        for name,choice in (("original",np.zeros(y.shape[:2],int)),("oracle",scores.argmax(2))):
            idx=(np.arange(len(y))[:,None],np.arange(2)[None,:],choice)
            metrics[name]=np.stack((scores[idx].mean(1),reward[idx].mean(1),y[idx].mean(1),np.zeros(len(y))),axis=1)
        ci=ci_factory(data["group"]);rr={}
        for name,val in metrics.items():
            if "random" in name and not name.endswith("mean"):continue
            row={k:ci(val[:,i]) for i,k in enumerate(("score","safe_metres","contact","brier")) if i<3 or name not in ("original","oracle")}
            for ref in ("original","direct","all_four","all_random_mean","geometry_supervised"):
                row["minus_"+ref+"_pp"]=ci(val[:,0]-metrics[ref][:,0])
            rr[name]=row
        output[menu]=rr
    save_json(OUT/"summary.json",{"cases":len(hits),"groups":len(set(data["group"])),"menus":output,
                                  "choices_sha256":file_hash(f),"outcomes_sha256":file_hash(BOARD/"private-labels.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("freeze","score"));p.add_argument("--wait",action="store_true")
    a=p.parse_args();freeze(a.wait) if a.stage=="freeze" else score()
