"""Infer one reusable visual headway distribution from crossed outcome-only probes."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from feedback_data import TASK,save_arrays,save_json
from motion_evidence import ci_factory
from motion_observed import read,ego_features,tracker_observation
from motion_action_range import decelerate
from world_action_menu import longitudinal_menu
from world_pair_physics import rollout_ego

OUT=TASK/"results/motion-clearance"
BASE=TASK/"inputs/world-motion"
WORLD_SPEED=np.array([.5,1.,1.5,4.,4.5,5.5])
NOISE=.035


def local_paths(ego,menu):
    state=np.array([0.,0.,0.,ego[0],ego[1]])
    controls=list(longitudinal_menu(state,16))
    if menu in ("five","dense"):
        controls += [decelerate(state,.75,2),decelerate(state,.25,2),decelerate(state,0.,4)]
    if menu=="dense":
        controls += [decelerate(state,q/100,2) for q in range(0,101,5) if q not in (25,45,75)]
    return np.asarray([rollout_ego(state,u)[:,:3] for u in controls])


def add_yaw(xy):
    xy=np.asarray(xy)
    delta=np.diff(xy,axis=1)
    yaw=np.arctan2(delta[:,:,1],delta[:,:,0])
    for k in range(1,yaw.shape[1]):
        yaw[:,k]=np.where(np.linalg.norm(delta[:,k],axis=1)>1e-4,yaw[:,k],yaw[:,k-1])
    return np.concatenate((xy,np.concatenate((np.zeros((len(xy),1)),yaw),axis=1)[:,:,None]),axis=2)


def geometry(paths,speeds):
    """Required initial centre range on a straight oncoming-time axis; distance is in metres."""
    q=np.asarray(paths,float);v=np.atleast_1d(speeds)
    if q.ndim!=3 or q.shape[1:]!=(17,3) or not np.isfinite(q).all():raise ValueError("Expected K x 17 ego poses")
    xy=q[:,:,:2];yaw=q[:,:,2]
    ax=np.abs(np.cos(yaw));ay=np.abs(np.sin(yaw))
    support=(np.abs(xy[:,:,1])<=.90+1.50*ay+.80*ax)
    extent=xy[:,:,0]+1.50*ax+.80*ay+2.10
    requirement=np.max(np.where(support[None,:,:],extent[None,:,:]-v[:,None,None]*np.arange(17)[None,None,:]*.25,-1e6),axis=2)
    d=np.linalg.norm(np.diff(xy,axis=1),axis=2).sum(1)
    return requirement,d


def camera_design(static):
    s=np.atleast_2d(static)
    found=s[:,6];z=np.where(found>0,np.clip(s[:,7],3.,70.),30.)
    v=np.clip(s[:,0],0,22);w=s[:,10];h=s[:,11]
    x=np.c_[found,v,np.square(v)/15.,np.log(z),z,w,h,
            found*(s[:,8]-.5),found*(s[:,9]+.5*h-.5),found*np.log(np.maximum(h,.01)/np.maximum(w,.01)),
            z*v/20.]
    return x,z,1-found


def distribution(beta,features,base,missing):
    p=features.shape[1]
    mu=base+features@beta[:p]
    logs=np.clip(beta[p]+missing*beta[p+1],-3.,4.)
    scale=.65+np.exp(logs)
    return mu,scale


@dataclass
class RangeModel:
    normalizer: StandardScaler
    beta: np.ndarray
    kind: str

    def values(self,static):
        x,b,m=camera_design(static)
        features=np.c_[np.ones(len(x)),np.clip(self.normalizer.transform(x),-4,4)]
        return distribution(self.beta,features,b,m)

    def risk(self,static,paths,speeds):
        thresholds,_=geometry(paths,speeds)
        mu,sigma=self.values(np.atleast_2d(static))
        return NOISE+(1-2*NOISE)*expit((thresholds-mu[0])/sigma[0])


def fit_range(static,required,contact,kind):
    x,b,m=camera_design(static)
    scaler=StandardScaler().fit(x)
    X=np.c_[np.ones(len(x)),np.clip(scaler.transform(x),-4,4)]
    n,p=X.shape
    order=np.argsort(required,axis=1,kind="stable")
    cut=np.take_along_axis(required,order,axis=1)
    y=np.take_along_axis(contact,order,axis=1).astype(float)
    cells=y.shape[1]
    # In interval j, exactly the smallest j required ranges are below the unknown actual range.
    predicted=np.arange(cells)[None,:]>=np.arange(cells+1)[:,None]
    err=(predicted[None,:,:]!=y[:,None,:]).sum(-1)
    interval=(1-NOISE)**(cells-err)*NOISE**err
    coeff=interval[:,:-1]-interval[:,1:]
    def objective(beta):
        mu,sigma=distribution(beta,X,b,m)
        logits=(cut-mu[:,None])/sigma[:,None]
        c=expit(logits)
        if kind=="joint":
            likelihood=np.maximum(interval[:,-1]+(coeff*c).sum(1),1e-12)
            loss=-np.log(likelihood).mean()
            dc=-coeff/likelihood[:,None]/n
        elif kind=="independent":
            pp=NOISE+(1-2*NOISE)*c
            loss=-np.mean(y*np.log(pp)+(1-y)*np.log1p(-pp))
            dc=(1-2*NOISE)*((1-y)/(1-pp)-y/pp)/(n*cells)
        else:raise ValueError(kind)
        t=dc*c*(1-c)
        dmu=-t.sum(1)/sigma
        dl=-(t*logits).sum(1)*(sigma-.65)/sigma
        grad=np.r_[X.T@dmu,dl.sum(),dl@m]
        penalty=np.r_[np.full(p,.005),.025,.025]
        penalty[0]=.0008
        # Same prior for both estimators. The joint likelihood represents one state with four probes.
        shift=beta.copy();shift[p]-=np.log(3.)
        return loss+float(.5*np.dot(penalty,shift**2)),grad+penalty*shift
    initial=np.r_[np.zeros(p),np.log(3.),0.]
    fit=minimize(objective,initial,jac=True,method="L-BFGS-B",
                 bounds=[(-30,30)]*p+[(-2.5,3.5),(-2,2)],options={"maxiter":300,"ftol":1e-11})
    if not fit.success:raise ValueError(f"Interval model failed: {fit.message}")
    return RangeModel(scaler,fit.x,kind)


def critic_features(static,paths,speeds):
    thresh,d=geometry(paths,speeds)
    xy=np.asarray(paths)[:,:,:2]
    shape=np.c_[d,xy[:,[4,8,12,16],:].reshape(len(d),-1),np.max(np.abs(xy[:,:,1]),axis=1)]
    n,k=thresh.shape;b=camera_design(static)[1][0]
    return np.concatenate((np.broadcast_to(static,(n,k,len(static))),np.broadcast_to(shape,(n,*shape.shape)),
                           np.broadcast_to(np.asarray(speeds)[:,None,None],(n,k,1)),thresh[:,:,None],
                           (thresh-b)[:,:,None]),axis=2)


@dataclass
class DirectCritic:
    tree: ExtraTreesRegressor

    def risk(self,static,paths,speeds):
        x=critic_features(static,paths,speeds)
        return np.clip(self.tree.predict(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2]),0.,1.)


@dataclass
class WidthPrior:
    def risk(self,static,paths,speeds):
        b,_=geometry(paths,speeds);_,z,absent=camera_design(static)
        return expit((b-z[0])/(3.5+5*absent[0]))


def act(model,static,paths,speeds,weights):
    weights=np.asarray(weights,float)
    if np.any(weights<0) or not np.isclose(weights.sum(),1):raise ValueError("Not a speed distribution")
    _,distance=geometry(paths,speeds)
    return int(np.argmax((1.-weights@model.risk(static,paths,speeds))*distance))


def static_input(c,detector):
    vis,_=tracker_observation(c["id"],detector=="ssdlite")
    return np.r_[ego_features(c),vis]


def fit_suite(cases,detector):
    # Only two source actions and binary contact labels. No depth, mesh dimensions or other menus are read.
    label={r["id"]:r["h4"]["contact"] for r in read(TASK/"results/world-motion/common-menu.json")["rows"]}
    stat=[];thresholds=[];outcomes=[];ordinary_x=[]
    for c in cases:
        x=static_input(c,detector);paths=local_paths(x,"fixed")
        v=np.array([c["speed_m_s"][w] for w in ("slow","fast")])
        req,_=geometry(paths,v)
        xx=critic_features(x,paths,v)
        stat.append(x);thresholds.append(req.ravel());outcomes.append(np.asarray(label[c["id"]],int).ravel())
        ordinary_x.extend(xx.reshape(-1,xx.shape[-1]))
    stat=np.stack(stat);thresholds=np.stack(thresholds);outcomes=np.stack(outcomes)
    critic=ExtraTreesRegressor(n_estimators=144,min_samples_leaf=3,max_depth=9,n_jobs=1,random_state=431).fit(
        np.asarray(ordinary_x),outcomes.ravel())
    models={k:fit_range(stat,thresholds,outcomes,k) for k in ("joint","independent")}
    models.update(direct=DirectCritic(critic),width=WidthPrior())
    return models


def freeze(detector):
    cases=read(BASE/"manifest.json")["cases"]
    folder=OUT/detector;folder.mkdir(parents=True,exist_ok=True)
    meta={"source":"fixed proceed/yield only, binary contact in two simulator-speed interventions",
          "source_hash":sha256(Path(__file__).read_bytes()).hexdigest(),"fits":{}}
    for k in ("omit0","omit1","omit2","dev"):
        eligible=[c for c in cases if c["fold"]<3 and (k=="dev" or c["fold"]!=int(k[-1]))]
        target=folder/(k+".joblib")
        suite=fit_suite(eligible,detector);joblib.dump(suite,target)
        meta["fits"][k]={"cases":len(eligible),"groups":sorted({c["group"] for c in eligible}),
                          "sha256":sha256(target.read_bytes()).hexdigest()}
    save_json(folder/"frozen.json",meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze",));p.add_argument("--detector",choices=("ssdlite","rcnn"),default="ssdlite")
    # Import by canonical module name so joblib remains usable from a different entry point.
    a=p.parse_args()
    from motion_clearance import freeze as freeze_models
    freeze_models(a.detector)
