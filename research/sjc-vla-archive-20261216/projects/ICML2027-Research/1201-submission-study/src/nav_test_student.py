"""Freeze raw-menu selectors independently of heldout scores, then pair them with official outcomes."""
import argparse
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import pickle
import sys
import joblib
import numpy as np

from study_common import TASK,PILOT,digest,load,save
sys.path.insert(0,str(TASK/"src/native"))
from sparse_dev import inputs
from archive_audit import METRICS
from build_scene_features import yaw

MANIFEST=TASK/"inputs/native/navtest-fresh"
ROOT=TASK/"results/native"
MODEL=ROOT/"sparse-dev/models.joblib"
CONTRACT=TASK/"notes/navtest-contract.md"


def locations(split):
    stage="navtest-dlc-check" if split=="engineering" else "navtest-locked"
    return ROOT/stage


@lru_cache(maxsize=2)
def frames(path):
    with Path(path).open("rb") as f:return pickle.load(f)


def history(split):
    manifest=MANIFEST/(split+".json")
    cases=load(manifest)["cases"]
    out={}
    for c in sorted(cases,key=lambda r:r["query"]["raw_path"]):
        q=c["query"]
        idx=q["frame_index"]
        hs=frames(q["raw_path"])[idx-3:idx+1]
        if idx<3 or [r["token"] for r in hs]!=c["history_frame_tokens"] or hs[-1]["token"]!=c["token"]:
            raise ValueError("Historical source does not match the visual decision anchor")
        t=np.asarray([int(v["timestamp"]) for v in hs])
        if np.min(np.diff(t))<=0:raise ValueError("Nonmonotonic measured camera time")
        end=np.asarray(hs[-1]["ego2global_translation"])
        face=yaw(hs[-1]["ego2global_rotation"])
        co,si=math.cos(face),math.sin(face)
        hvec=[int(a) for a in hs[-1]["driving_command"]]
        for f in hs:
            x,y=(np.asarray(f["ego2global_translation"])-end)[:2]
            dyaw=yaw(f["ego2global_rotation"])-face
            hvec.extend([co*x+si*y,-si*x+co*y,math.atan2(math.sin(dyaw),math.cos(dyaw)),*map(float,f["ego_dynamic_state"][:4])])
        if len(hvec)!=32 or not np.isfinite(hvec).all():raise ValueError("Wrong feature size or coordinates")
        out[c["token"]]={"features":hvec,"times":t.tolist(),"recording":c["session"],"scene":c["scene"]}
    dest=MANIFEST/(split+"-preaction.json")
    save(dest,{"manifest_sha256":digest(manifest),"source_code":digest(__file__),"rows":out},immutable=True)
    print(split,len(out),"pre-action histories",flush=True)


def columns_from_engineering(size):
    cases=load(MANIFEST/"engineering.json")["cases"]
    vals=np.asarray([[v["score"] for v in load(locations("engineering")/"official/rows"/(c["token"]+".json"))["candidates"][:size]] for c in cases])
    return int(vals.mean(axis=0).argmax())


def predict(split):
    root=locations(split)
    manifest=MANIFEST/(split+".json")
    cases=load(manifest)["cases"]
    context=load(MANIFEST/(split+"-preaction.json"))
    if context["manifest_sha256"]!=digest(manifest):raise ValueError("Context source changed")
    tokens=[c["token"] for c in cases]
    trajectories=[]
    hashes={}
    for c in cases:
        token=c["token"]
        path=root/"inference/infer"/(token+".json")
        row=load(path)
        ctx=context["rows"][token]
        if row["manifest_sha256"]!=digest(manifest) or row["observation"]["published_timestamps_us"]!=ctx["times"]:
            raise ValueError("Prediction and pre-action input identity differ")
        if np.max(row["observation"]["camera_timestamps_us"])>ctx["times"][-1]:
            raise ValueError("Camera feature postdates decision")
        actions=row["actions"]
        if [a["branch"] for a in actions]!=(["rl-greedy"]*3+["il-greedy"]*3+["rl-sampled-0"]*2+["rl-sampled-1"]*2):
            raise ValueError("Unexpected model-action family order")
        trajectories.append([a["submitted_trajectory"] for a in actions])
        hashes[token]=digest(path)
    stack=np.asarray(trajectories,np.float32)
    features={k:v["features"] for k,v in context["rows"].items()}
    models=joblib.load(MODEL)
    selections={}
    for k in (6,10):
        t=stack[:,:k]
        x,d,e=inputs({"trajectory":t,"token":tokens},features,0)
        length=np.linalg.norm(np.diff(t[...,:2],axis=2,prepend=np.zeros((len(t),k,1,2))),axis=-1).sum(axis=2)
        selected={"original_rl":np.zeros(len(t),int),"train_rl_slot_1":np.ones(len(t),int),
                  "medoid":d.mean(axis=2).argmin(axis=1),"endpoint":e.argmax(axis=1),
                  "arc_length":length.argmax(axis=1),"forward":t[:,:,-1,0].argmax(axis=1)}
        if split=="locked":selected["engineering_best_fixed"]=np.full(len(t),columns_from_engineering(k))
        for name,est in models.items():
            if x.shape[-1]!=est.n_features_in_:raise ValueError("Training and held-out feature dimensions differ")
            selected[name]=est.predict(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2]).argmax(axis=1)
        selections[str(k)]={name:v.astype(int).tolist() for name,v in selected.items()}
    out={"manifest_sha256":digest(manifest),"models_sha256":digest(MODEL),"histories_sha256":digest(MANIFEST/(split+"-preaction.json")),
         "protocol_sha256":digest(CONTRACT),"selector_code_sha256":digest(__file__),"input_sha256":hashes,
         "recordings":[c["session"] for c in cases],"tokens":tokens,"menus":selections}
    save(root/"policy-selection-lock.json",out,immutable=True)
    print(split,len(tokens),"selection frozen",flush=True)


def bootstrap(x,groups):
    keys,inv=np.unique(groups,return_inverse=True)
    counts=np.bincount(inv);sums=np.bincount(inv,weights=x)
    draws=np.random.default_rng(12012026).integers(0,len(keys),(20000,len(keys)))
    return np.quantile(sums[draws].sum(axis=1)/counts[draws].sum(axis=1),[.025,.975]).tolist()


def evaluate(split):
    root=locations(split)
    locked=load(root/"policy-selection-lock.json")
    cases=load(MANIFEST/(split+".json"))["cases"]
    assert locked["tokens"]==[r["token"] for r in cases] and locked["protocol_sha256"]==digest(CONTRACT)
    table=[]
    for c in cases:
        r=load(root/"official/rows"/(c["token"]+".json"))
        if r["prediction_sha256"]!=locked["input_sha256"][c["token"]]:raise ValueError("Different exact action table")
        table.append([[v[metric] for metric in METRICS] for v in r["candidates"]])
    all_scores=np.asarray(table)
    groups=np.asarray(locked["recordings"])
    result={}
    for k,cho in locked["menus"].items():
        scores=all_scores[:,:int(k)]
        vals=scores[:,:,0]*100
        policies={**cho,"oracle":vals.argmax(axis=1).tolist()}
        rows=np.arange(len(vals))
        selected={name:vals[rows,col] for name,col in policies.items()}
        methods={}
        for name,col in policies.items():
            v=selected[name]
            metrics=scores[rows,col].mean(axis=0)
            methods[name]={"pdms":float(v.mean()),"components":dict(zip(METRICS,map(float,metrics))),
                           "selected_slots":dict(Counter(map(str,col))),"imperfect_nc":int((scores[rows,col,1]<1).sum())}
        comps={}
        for key in ("budget1","budget2"):
            focal=selected[key+"/same_context_residual"]
            for ref in (key+"/same_prior_and_paid","original_rl","train_rl_slot_1","engineering_best_fixed","medoid","full_supervision"):
                if ref not in selected:continue
                diff=focal-selected[ref]
                comps[key+" minus "+ref]={"delta_pdms":float(diff.mean()),"ci95_recording":bootstrap(diff,groups),
                           "better_1":int((diff>=1).sum()),"worse_1":int((diff<=-1).sum())}
        result[k]={"methods":methods,"comparisons":comps,"nc_varies":int(np.ptp(scores[:,:,1],axis=1).astype(bool).sum()),
                   "first_collision_rescuable":int(((scores[:,0,1]<1)&(scores[:,:,1].max(axis=1)==1)).sum())}
    dest=root/"student-results.json"
    save(dest,{"cases":len(cases),"recordings":len(set(groups)),"policy_lock_sha":digest(root/"policy-selection-lock.json"),
               "menus":result,"measure":"NAVSIM v1.1 single-candidate PDMS"},immutable=True)
    print(dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("history","predict","evaluate"))
    p.add_argument("split",choices=("engineering","locked"))
    args=p.parse_args()
    {"history":history,"predict":predict,"evaluate":evaluate}[args.stage](args.split)
