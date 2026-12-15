"""Training-only geometric supervision with the same current RGB inputs at deployment."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from feedback_data import TASK,save_arrays,save_json
from motion_clearance import BASE,camera_design,local_paths,static_input
from motion_clearance_eval import PROFILES,candidates,feedback,obs_speeds,file_hash
from motion_evidence import ci_factory
from motion_observed import read

OUT=TASK/"results/motion-privileged-teacher"


def forest(x,y):
    return ExtraTreesRegressor(n_estimators=144,min_samples_leaf=3,max_depth=9,random_state=431,n_jobs=1).fit(x,y)


def actual_geometry(cs):
    # Used only for training this designated privileged teacher. A deployed policy never reads these fields.
    table={p["pair_id"]:p["added_actor"]["wlh_m"] for p in read(TASK/"inputs/world-pairs/pairs.json")
           if p.get("added_actor") is not None and "wlh_m" in p["added_actor"]}
    return np.stack([[c["gap_m"],table[c["pair_id"]][1],table[c["pair_id"]][0]] for c in cs])


@dataclass
class GeometryTeacher:
    tree: ExtraTreesRegressor
    errors: np.ndarray

    def risk(self,static,paths,speeds):
        x=np.atleast_2d(static);pred=self.tree.predict(x)[0].copy()
        pred[0]+=camera_design(x)[1][0]
        g,l,w=(pred[None,:]+self.errors).T
        g=np.maximum(g,2);l=np.clip(l,1,15)/2;w=np.clip(w,.5,4.5)/2
        q=np.asarray(paths);t=np.arange(17)*.25
        # Vector dimensions are speed, candidate, calibration residual, and physical time.
        yaw=q[None,:,None,:,2];c=np.cos(yaw);s=np.sin(yaw)
        dx=g[None,None,:,None]+np.asarray(speeds)[:,None,None,None]*t[None,None,None,:]-q[None,:,None,:,0]
        dy=-q[None,:,None,:,1]
        al=np.abs(c);as_=np.abs(s);l=l[None,None,:,None];w=w[None,None,:,None]
        hits=((np.abs(dx)<=1.5*al+.8*as_+l)&(np.abs(dy)<=1.5*as_+.8*al+w)&
              (np.abs(c*dx+s*dy)<=1.5+l*al+w*as_)&(np.abs(-s*dx+c*dy)<=.8+l*as_+w*al))
        return hits.any(-1).mean(2)


def freeze():
    cs=read(BASE/"manifest.json")["cases"];OUT.mkdir(parents=True,exist_ok=True)
    meta={}
    for name in ("omit0","omit1","omit2","dev"):
        rows=[c for c in cs if c["fold"]<3 and (name=="dev" or c["fold"]!=int(name[-1]))]
        x=np.stack([static_input(c,"ssdlite") for c in rows]);y=actual_geometry(rows)
        y[:,0]-=camera_design(x)[1]
        f=np.array([c["fold"] for c in rows]);err=np.empty_like(y)
        for v in np.unique(f):
            ix=f==v;err[ix]=y[ix]-forest(x[~ix],y[~ix]).predict(x[ix])
        sort=np.argsort(err[:,0])
        # Fixed-sized, deterministic, evenly spaced source residual quantiles.
        pts=sort[np.rint(np.linspace(0,len(err)-1,min(65,len(err)))).astype(int)]
        model=GeometryTeacher(forest(x,y),err[pts]);path=OUT/(name+".joblib");joblib.dump(model,path,compress=3)
        meta[name]={"cases":len(rows),"groups":sorted({c["group"] for c in rows}),"sha256":file_hash(path)}
    save_json(OUT/"frozen.json",meta)


def evaluate(profile):
    cases=read(PROFILES[profile])["cases"];models={n:joblib.load(OUT/(n+".joblib")) for n in ("dev","omit0","omit1","omit2")}
    scores={}
    for menu in ("fixed","il3","rl2","dense"):
        lookup=feedback(menu);library=candidates(menu);arrays={}
        for i,c in enumerate(cases):
            x=static_input(c,"ssdlite");k=c.get("parent_id",c["id"]);paths=library[k] if library else local_paths(x,menu)
            v=obs_speeds(c,x,"ssdlite",profile)
            support=np.unique(np.r_[v["history"][0][0],v["history"][1][0],v["exact_speed_diagnostic"][0][0],v["exact_speed_diagnostic"][1][0]])
            model=models[f"omit{c['fold']}" if c["fold"]<3 else "dev"]
            risk=model.risk(x,paths,support)
            contact,dist=lookup[k];u=(1-risk)*dist
            for typ in ("history","exact_speed_diagnostic"):
                acts=np.array([(w@u[np.searchsorted(support,vel)]).argmax() for vel,w in v[typ]])
                value=(~contact[np.arange(2),acts])*dist[acts]
                arrays.setdefault(typ,[]).append(value.mean()/max(dist)*100)
        x=np.array([c["group"] for c in cases]);f=np.array([c["fold"] for c in cases])
        output={}
        for pop,ix in (("group_oof",np.ones(len(f),bool)),("unfit34",f>=3),("fold4",f==4)):
            ci=ci_factory(x[ix]);output[pop]={k:ci(np.array(q)[ix]) for k,q in arrays.items()}
        scores[menu]=output
        save_arrays(OUT/f"{menu}-{profile}.npz",id=np.array([c["id"] for c in cases]),group=x,fold=f,**arrays)
    save_json(OUT/(profile+"-summary.json"),scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("freeze","evaluate"))
    p.add_argument("--profile",choices=PROFILES,default="constant");a=p.parse_args()
    from motion_privileged_teacher import freeze as fit
    if a.stage=="freeze":fit()
    else:evaluate(a.profile)
