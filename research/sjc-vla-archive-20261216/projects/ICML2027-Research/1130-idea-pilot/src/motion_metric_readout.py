"""Read terminal speed from a single tracked video and combine it with action-conditioned returns."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feedback_data import TASK,save_json,save_arrays
from motion_evidence import ci_factory
from motion_observed import ego_features,read,tracker_observation
from motion_price import model

OUT=TASK/"results/motion-measurement"
PARENTS=TASK/"inputs/world-motion"
PROFILES={"constant":PARENTS/"manifest.json","endpoints":PARENTS/"equal-endpoints.json",
          "late":TASK/"inputs/world-late-ramp/late-ramp.json"}


def optics(row):
    t=np.asarray(row["time_s"])[:-1]
    dx=np.asarray(row["longitudinal_ego_m"])[:-1]
    relative=1/np.maximum(row["scale"][:3],.18)-1.
    # Two local motion models. The quadratic fit carries an unknown acceleration as a nuisance.
    line=np.linalg.pinv(t[:,None])[0]
    quad=np.linalg.pinv(np.stack((t,.5*t*t),axis=1))[0]
    recent=np.array([0.,0.,1/t[-1]])
    derivative=np.stack((line,quad,recent))
    depth=np.array([row["width_depth"],row["height_depth"],row["plane_depth"]])
    lens=np.outer(derivative@relative,depth)
    con=np.asarray(row["correlation"])
    mask=np.asarray(row["valid"],float)
    # The first element always uses the measured quadratic derivative and width prior, in m/s.
    return np.asarray([lens[1,0],*(derivative@dx),*lens.ravel(),*np.clip(relative,-2,2),
                       *con,*mask,float(row["present"]),*depth]),float((derivative@dx)[1]+lens[1,0])


def dataset(profile,detector,menu):
    cases=read(PROFILES[profile])["cases"]
    name="qwen-menu" if menu=="qwen" else "common-menu"
    labels={r["id"]:r for r in read(TASK/f"results/world-motion/{name}.json")["rows"]}
    paths=read(PARENTS/"native-menu-features.json") if menu=="qwen" else {}
    rows=[]
    for c in cases:
        feature=TASK/f"results/motion-template/{detector}"/(c["id"]+".json")
        if not feature.exists():raise FileNotFoundError(feature)
        visual=read(feature)["worlds"];s=[];raw=[]
        for side in ("slow","fast"):
            h,v=optics(visual[side]);s.append(h);raw.append(v)
        parent=c.get("parent_id",c["id"])
        percept,track=tracker_observation(c["id"],detector=="ssdlite")
        static=np.r_[ego_features(c),percept]
        if menu=="qwen":static=np.r_[static,np.asarray(paths[parent]["local_candidate_xy_m"])[:,[4,8,12,16],:].ravel()]
        speed=np.array([c["speed_m_s"][w] for w in ("slow","fast")])
        rows.append((c["id"],parent,c["group"],c["fold"],static,np.asarray(s),np.asarray(raw),track,
                     np.asarray(labels[parent]["h4"]["score"]),speed))
    names=("id","parent","group","fold","static","motion","raw","track","r","speed")
    return {k:np.asarray(val) for k,val in zip(names,zip(*rows,strict=True),strict=True)}


def take(x,ix):return {k:v[ix] for k,v in x.items()}


def combine(a,b):return {k:np.concatenate((a[k],b[k])) for k in a}


def measurement_inputs(data):
    x=data["motion"]
    static=np.repeat(data["static"][:,None,:12],2,axis=1)
    # All entries are from the same observed world. Relative range, per-match confidence and
    # detector size jitter are available in a real video before the driving action is chosen.
    top=np.clip(x[:,:,4:13],-26,26)
    agreement=x[:,:,16:19].mean(-1,keepdims=True)
    return np.concatenate((static,x[:,:,:4],top,top*agreement,x[:,:,13:],data["track"]),axis=2)


def velocity_model(train,mode):
    x=measurement_inputs(train);y=train["speed"]
    n,w,d=x.shape
    sc=StandardScaler().fit(x.reshape(-1,d));u=sc.transform(x.reshape(-1,d)).reshape(n,w,d)
    if mode=="point":
        X=u.reshape(-1,d);Y=y.ravel();weights=np.ones(len(Y))
    else:
        order=np.arange(n)
        if mode=="shuffle":
            # Preserve every original single-world input and target in the ordinary loss.
            # Mismatched pairs still receive their own true velocity difference.
            rng=np.random.default_rng(42013)
            for _ in range(5000):
                order=rng.permutation(n)
                if (train["group"]!=train["group"][order]).all():break
            if (train["group"]==train["group"][order]).any():raise ValueError("Cross-reconstruction control failed")
        delta=u[order,1]-u[:,0];target=y[order,1]-y[:,0]
        # Intercept cancels in a contrast. An explicit column avoids fitting one on that block.
        X=np.vstack((np.c_[u.reshape(-1,d),np.ones(2*n)],np.c_[delta,np.zeros(n)]))
        Y=np.r_[y.ravel(),target];weights=np.r_[np.ones(2*n),np.full(n,2.)]
    if mode=="point":X=np.c_[X,np.ones(2*n)]
    reg=Ridge(alpha=12.,fit_intercept=False).fit(X,Y,sample_weight=weights)
    def predict(data):
        x=measurement_inputs(data);z=sc.transform(x.reshape(-1,d))
        return reg.predict(np.c_[z,np.ones(len(z))]).reshape(len(x),2)
    return predict


def fit_policies(train,test):
    # One physical payoff table per present state, even if it had several earlier histories.
    _,unique=np.unique(train["parent"],return_index=True)
    state=take(train,unique)
    advantage=state["r"][:,:,1]-state["r"][:,:,0]
    conditional=model(state["static"],advantage)
    dv=conditional.predict(test["static"])
    generic=model(state["static"],advantage.mean(1))
    default=generic.predict(test["static"])>0
    cond={"static":np.repeat(default[:,None],2,axis=1),
          "state_type_known":dv>0,"oracle":test["r"].argmax(2)}
    speeds={"analytic":test["raw"]}
    pred_probs={"analytic":expit((3.-speeds["analytic"])/.9)}
    for mode in ("point","pair","shuffle"):
        # Calibrate the decision scores on source reconstructions unseen by that speed fit.
        cross=np.empty_like(train["speed"])
        for fold in np.unique(train["fold"]):
            ix=train["fold"]==fold
            cross[ix]=velocity_model(take(train,~ix),mode)(take(train,ix))
        calibration=LogisticRegression(C=1.,random_state=455).fit(cross.reshape(-1,1),
                         np.broadcast_to([1,0],cross.shape).ravel())
        v=velocity_model(train,mode)(test)
        speeds[mode]=v
        pred_probs[mode]=calibration.predict_proba(v.reshape(-1,1))[:,1].reshape(v.shape)
    for method,slow in pred_probs.items():
        cond[method]=(slow*dv[:,0,None]+(1-slow)*dv[:,1,None])>0
    train_x=np.concatenate((np.repeat(train["static"][:,None,:],2,axis=1),measurement_inputs(train)),axis=2)
    test_x=np.concatenate((np.repeat(test["static"][:,None,:],2,axis=1),measurement_inputs(test)),axis=2)
    delta=train["r"][:,:,1]-train["r"][:,:,0]
    cond["direct_tree"]=model(train_x.reshape(-1,train_x.shape[-1]),delta.ravel()).predict(
        test_x.reshape(-1,test_x.shape[-1])).reshape(len(test_x),2)>0
    return {**{"action_"+k:v.astype(int) for k,v in cond.items()},
            **{"v_"+k:v for k,v in speeds.items()},**{"p_"+k:v for k,v in pred_probs.items()}}


def estimate(source,destination,profile):
    outputs={};covered=np.zeros(len(destination["id"]),bool)
    for f in np.unique(destination["fold"]):
        tr=(source["fold"]<3)&(source["fold"]!=f);te=destination["fold"]==f
        if set(source["group"][tr])&set(destination["group"][te]):raise ValueError("Reconstruction leakage")
        predicted=fit_policies(take(source,tr),take(destination,te))
        for k,v in predicted.items():
            if k not in outputs:outputs[k]=np.empty((len(covered),)+v.shape[1:],dtype=v.dtype)
            outputs[k][te]=v
        covered[te]=True
    if not covered.all():raise ValueError("Missing predictions")
    return outputs


def run(a):
    expected=read(PROFILES[a.profile])["cases"]
    for profile in {a.profile,"constant","endpoints"}:
        rows=read(PROFILES[profile])["cases"]
        while any(not (TASK/f"results/motion-template/{a.detector}"/(r["id"]+".json")).exists() for r in rows):
            if not a.wait:raise FileNotFoundError("Single-world tracking incomplete")
            time.sleep(20)
    source=dataset("constant",a.detector,a.menu)
    if a.training=="mixed":source=combine(source,dataset("endpoints",a.detector,a.menu))
    dest=dataset(a.profile,a.detector,a.menu)
    out=estimate(source,dest,a.profile)
    tag=f"{a.menu}-{a.detector}-{a.training}-{a.profile}"
    save_arrays(OUT/(tag+".npz"),id=dest["id"],group=dest["group"],fold=dest["fold"],**out)
    summary={}
    for k,ix in (("all_oof",np.ones(len(expected),bool)),("fold4",dest["fold"]==4)):
        r=dest["r"][ix];y=dest["speed"][ix];ci=ci_factory(dest["group"][ix]);ii=np.arange(len(r))[:,None]
        values={name[7:]:r[ii,np.arange(2)[None,:],v[ix]].mean(1) for name,v in out.items() if name.startswith("action_")}
        result={"cases":len(r),"groups":len(set(dest["group"][ix])),"methods":{}}
        for name,val in values.items():
            row={"score":ci(val),"net":ci(val-values["static"]),"unique":ci(val-r.mean(1).max(1)),
                 "minus_point":ci(val-values["point"]),"minus_tree":ci(val-values["direct_tree"])}
            if name in ("point","pair","shuffle","analytic"):
                v=out["v_"+name][ix];prob=out["p_"+name][ix]
                row.update(speed_mae=ci(np.abs(v-y).mean(1)),rank=ci((v[:,1]>v[:,0]).astype(float)),
                           absolute_type_accuracy=ci(((prob>.5)==np.array([True,False])).mean(1)))
            result["methods"][name]=row
        summary[k]=result
    save_json(OUT/(tag+".json"),summary)
    print(tag,summary["all_oof"]["methods"]["pair"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=PROFILES,default="constant");p.add_argument("--training",choices=("mixed","constant"),default="mixed")
    p.add_argument("--detector",choices=("ssdlite","rcnn"),default="ssdlite");p.add_argument("--menu",choices=("qwen","fixed"),default="qwen")
    p.add_argument("--wait",action="store_true");run(p.parse_args())
