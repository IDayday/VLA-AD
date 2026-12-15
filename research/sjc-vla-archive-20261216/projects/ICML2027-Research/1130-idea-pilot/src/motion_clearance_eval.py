"""Freeze action selections for unseen menus before opening their simulator feedback."""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np

from feedback_data import TASK,save_arrays,save_json
from motion_clearance import OUT,BASE,WORLD_SPEED,act,add_yaw,local_paths,static_input
from motion_evidence import ci_factory
from motion_metric_readout import optics
from motion_observed import read

PROFILES={"constant":BASE/"manifest.json","endpoints":BASE/"equal-endpoints.json",
          "late":TASK/"inputs/world-late-ramp/late-ramp.json"}
MENUS=("fixed","five","dense","rl2","il3")


def file_hash(path):return sha256(Path(path).read_bytes()).hexdigest()


@lru_cache
def candidates(menu):
    if menu=="rl2":
        return {k:add_yaw(np.asarray(v["local_candidate_xy_m"])) for k,v in read(BASE/"native-menu-features.json").items()}
    if menu=="il3":
        with np.load(TASK/"results/world-motion/native-il-menu/features.npz") as f:
            return dict(zip(f["id"],f["local_xy_yaw"],strict=True))
    return {}


@lru_cache
def read_probs(path):
    with np.load(path) as f:return {k:i for i,k in enumerate(f["id"])},f["p_point"]


def obs_speeds(c,static,detector,profile):
    ident=c["id"]
    folder="world-ssdlite" if detector=="ssdlite" else "world-rgb-tracker"
    rec=read(TASK/f"results/{folder}/motion"/(ident+".json"))["worlds"]
    texture=read(TASK/f"results/motion-template/{detector}"/(ident+".json"))["worlds"]
    ids,probs=read_probs(TASK/f"results/motion-measurement/qwen-{detector}-mixed-{profile}.npz")
    policies={q:[] for q in ("history","static_prior","calibrated_motion","exact_speed_diagnostic")}
    for j,w in enumerate(("slow","fast")):
        row=texture[w];tr=rec[w]["track"]
        v=optics(row)[1] if row["present"] and sum(row["valid"])>=2 else (
            tr["speed_quadratic_mps"] if tr["found"] else static[0])
        p=probs[ids[ident],j]
        policies["history"].append((np.clip(np.clip(v,0,30)+np.array([-1.5,0,1.5]),0,30),np.array([.2,.6,.2])))
        policies["static_prior"].append((WORLD_SPEED,np.full(6,1/6)))
        policies["calibrated_motion"].append((WORLD_SPEED,np.r_[np.full(3,p/3),np.full(3,(1-p)/3)]))
        # Privileged branch evaluated independently and never used to choose a deployable policy.
        policies["exact_speed_diagnostic"].append((np.array([c["speed_m_s"][w]]),np.ones(1)))
    return policies


def prepare(profile,menu,detector):
    cs=read(PROFILES[profile])["cases"]
    location=OUT/detector/"choices"/(menu+"-"+profile+".npz")
    fits={k:joblib.load(OUT/detector/(k+".joblib")) for k in ("omit0","omit1","omit2","dev")}
    target=candidates(menu);outputs={}
    for i,c in enumerate(cs):
        x=static_input(c,detector)
        parent=c.get("parent_id",c["id"])
        paths=target[parent] if menu in ("rl2","il3") else local_paths(x,menu)
        modelkey=f"omit{c['fold']}" if c["fold"]<3 else "dev"
        speeds=obs_speeds(c,x,detector,profile)
        support=np.unique(np.concatenate([v for byworld in speeds.values() for v,_ in byworld]))
        distance=np.linalg.norm(np.diff(paths[:,:,:2],axis=1),axis=2).sum(1)
        for model,scorer in fits[modelkey].items():
            scores=(1-scorer.risk(x,paths,support))*distance[None,:]
            for name,byworld in speeds.items():
                key=model+"_"+name
                if key not in outputs:outputs[key]=np.zeros((len(cs),2),int)
                outputs[key][i]=[(weight@scores[np.searchsorted(support,v)]).argmax() for v,weight in byworld]
    save_arrays(location,id=np.array([c["id"] for c in cs]),parent=np.array([c.get("parent_id",c["id"]) for c in cs]),
                group=np.array([c["group"] for c in cs]),fold=np.array([c["fold"] for c in cs]),**outputs)
    save_json(location.with_suffix(".json"),{"cases":len(cs),"menu":menu,"profile":profile,
        "choices_sha256":file_hash(location),"entrypoint_sha256":file_hash(__file__),
        "frozen_source":file_hash(OUT/detector/"frozen.json"),"states_with_both_worlds":len(cs)})


def feedback(menu):
    if menu in ("fixed","five","dense"):
        with np.load(TASK/"results/motion-action-range/cells.npz") as f:
            n={"fixed":2,"five":5,"dense":len(f["actions"])}[menu]
            return {k:(hit,dist) for k,hit,dist in zip(f["id"],f["contact"][:,:,:n],f["distance"][:,:n],strict=True)}
    if menu=="rl2":
        return {v["id"]:(np.array(v["h4"]["contact"]),np.array(v["h4"]["path_metres"]))
                for v in read(TASK/"results/world-motion/qwen-menu.json")["rows"]}
    root=TASK/"results/world-motion/native-il-menu"
    with np.load(root/"labels.npz") as y,np.load(root/"features.npz") as x:
        if not np.array_equal(y["id"],x["id"]):raise ValueError("IL menu index mismatch")
        return {k:(hit,dist) for k,hit,dist in zip(y["id"],y["foreground_contact"],x["nominal_metres"],strict=True)}


def assess(profile,menu,detector):
    location=OUT/detector/"choices"/(menu+"-"+profile+".npz")
    if read(location.with_suffix(".json"))["choices_sha256"]!=file_hash(location):raise ValueError("Choices changed")
    lookup=feedback(menu)
    with np.load(location) as f:data={k:f[k] for k in f.files}
    hit,distance=map(np.stack,zip(*(lookup[k] for k in data["parent"]),strict=True))
    reward=(~hit)*distance[:,None,:];score=100*reward/np.maximum(distance.max(1),1e-7)[:,None,None]
    action={k:v for k,v in data.items() if k not in ("id","parent","fold","group")}
    action["original"]=np.zeros((len(hit),2),int)
    action["best_common_oracle"]=np.repeat(score.mean(1).argmax(1)[:,None],2,axis=1)
    action["oracle"]=score.argmax(2)
    def at(field,a):return field[np.arange(len(hit))[:,None],np.arange(2)[None,:],a].mean(1)
    scores={k:at(score,a) for k,a in action.items()}
    summary={}
    for pop,ix in (("group_oof",np.ones(len(hit),bool)),("unfit34",data["fold"]>=3),("fold4",data["fold"]==4)):
        ci=ci_factory(data["group"][ix]);stat={}
        for k,a in action.items():
            v=scores[k]
            metrics={"score":ci(v[ix]),"safe_metres":ci(at(reward,a)[ix]),"contact":ci(at(hit,a)[ix]),
                     "minus_original":ci((v-scores["original"])[ix]),
                     "minus_original_m":ci((at(reward,a)-at(reward,action["original"]))[ix]),
                     "switch_world":int((a[ix,0]!=a[ix,1]).sum())}
            for baseline in ("independent_history","direct_history","width_history","joint_static_prior"):
                metrics["minus_"+baseline]=ci((v-scores[baseline])[ix])
            stat[k]=metrics
        summary[pop]={"cases":int(ix.sum()),"reconstructions":len(set(data["group"][ix])),"methods":stat}
    save_json(OUT/detector/"evaluation"/(menu+"-"+profile+".json"),summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","score"));p.add_argument("--profile",choices=PROFILES,required=True)
    p.add_argument("--menu",choices=MENUS,required=True);p.add_argument("--detector",choices=("rcnn","ssdlite"),default="ssdlite")
    a=p.parse_args();(prepare if a.stage=="prepare" else assess)(a.profile,a.menu,a.detector)
