"""Matched linear constraints on a one-world kernel regressor with fixed hyperparameters."""

import hashlib

import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesRegressor

from motion_factor_data import subset,worlds

FEATURES={"fusion":["hidden","plan","vision","multiflow"],"rgb":["vision","multiflow"],"qwen":["hidden","plan"]}


def rbf(x,z,linear=None):
    dot=x@z.T if linear is None else linear
    d=np.maximum((x*x).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*dot,0)
    return np.exp(-.5*d)


class Kernel:
    def __init__(self,train,channel,auxiliary=False):
        self.temporal=[*FEATURES[channel]]+(["aux"] if auxiliary else [])
        self.center={}
        self.scale={}
        self.basis={}
        for key in ["static",*self.temporal]:
            x=train[key]
            self.center[key]=x.mean(0)
            sd=x.std(0)
            self.scale[key]=np.where(sd>1e-5,sd,1.)
            self.basis[key]=self.standard(x,key)

    def standard(self,x,key):
        return np.clip((x-self.center[key])/self.scale[key],-8,8)/np.sqrt(x.shape[-1])

    def evaluate(self,world):
        static=rbf(self.standard(world["static"],"static"),self.basis["static"])
        temporal=0
        for k in self.temporal:
            x=self.standard(world[k],k);z=self.basis[k];linear=x@z.T
            temporal=temporal+(linear+rbf(x,z,linear))/2
        return 1+static+(0.5+0.5*static)*temporal/len(self.temporal)


def edge_families(data):
    n=len(data["id"])
    idx=np.arange(n)
    primary={p:i for i,p in enumerate(data["parent"]) if data["profile"][i]=="constant"}
    pairs=[]
    for side in range(2):
        ep=idx[data["profile"]=="endpoints"]
        a=np.array([2*primary[data["parent"][i]]+side for i in ep],dtype=int)
        b=2*ep+side
        pairs.append((a,b,"same"))
    for q in np.unique(data["profile"]):
        ids=idx[data["profile"]==q]
        pairs.append((2*ids,2*ids+1,"future"))
    return pairs


def observation_weights(data):
    _,inv,counts=np.unique(data["parent"],return_counts=True,return_inverse=True)
    return np.repeat(1/counts[inv],2)


def weight_matrix(data,mode):
    w=observation_weights(data)
    W=np.diag(w)
    if mode=="point":return W
    families=edge_families(data)
    totals={kind:sum(len(a) for a,b,k in families if k==kind) for kind in ("same","future")}
    static=np.repeat(data["static"],2,axis=0)
    sd=static.std(0)
    z=(static-static.mean(0))/np.where(sd>1e-5,sd,1)
    g=np.repeat(data["group"],2)
    for a,b,kind in families:
        if not len(a):continue
        if mode=="shuffled":
            gap=np.mean((z[a,None,:]-z[b][None,:,:])**2,axis=2)
            gap[g[a,None]==g[b][None,:]]=1.e8
            ar,br=linear_sum_assignment(gap)
            assert np.array_equal(ar,np.arange(len(a)))
            b=b[br]
            if np.any(g[a]==g[b]):raise ValueError("No disjoint reconstruction match")
        weight=.5*w.sum()/totals[kind]
        np.add.at(W,(a,a),weight)
        np.add.at(W,(b,b),weight)
        np.add.at(W,(a,b),-weight)
        np.add.at(W,(b,a),-weight)
    return W


class RidgePolicy:
    def __init__(self,data,y,channel,mode,aux=None):
        x=worlds(data)
        if aux is not None:x["aux"]=np.asarray(aux).reshape(-1,1)
        self.kernel=Kernel(x,channel,aux is not None)
        kernel=self.kernel.evaluate(x)
        W=weight_matrix(data,mode)
        inv=cho_solve(cho_factor(W),np.eye(len(y)))
        self.coef=solve(kernel+inv,y,assume_a="pos")
        self.aux=None

    def decision(self,x):
        if self.aux is not None:
            x={**x,"aux":self.aux.decision(x)[:,None]}
        return self.kernel.evaluate(x)@self.coef

    def single_world(self,*,static,hidden,plan,vision,multiflow):
        arrays=dict(static=static,hidden=hidden,plan=plan,vision=vision,multiflow=multiflow)
        if any(np.ndim(v)!=1 for v in arrays.values()):raise ValueError("Expected one world's vectors")
        score=float(self.decision({k:v[None,:] for k,v in arrays.items()})[0])
        return score,int(score>0)


def delta(data):
    return (data["scores"][:,:,1]-data["scores"][:,:,0]).ravel()/100.


def teacher(data,kind):
    if kind=="speed":
        return np.tile([-1.,1.],len(data["id"]))
    return delta(data)


def auxiliary(data,kind):
    groups=sorted(set(data["group"]),key=lambda g:hashlib.sha256(("factor-source:"+g).encode()).digest())
    folds={g:j%3 for j,g in enumerate(groups)}
    fold=np.array([folds[g] for g in data["group"]])
    oof=np.empty(2*len(fold))
    for f in range(3):
        s=subset(data,fold!=f);t=subset(data,fold==f)
        model=RidgePolicy(s,teacher(s,kind),"fusion","point")
        oof[np.repeat(fold==f,2)]=model.decision(worlds(t))
    return oof,RidgePolicy(data,teacher(data,kind),"fusion","point")


def tree(X,y,w):
    return ExtraTreesRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=1,random_state=6131).fit(X,y,sample_weight=w)


def fit_models(data):
    y=delta(data)
    models={}
    for ch in ("fusion","rgb","qwen"):
        for mode in ("point","paired","shuffled") if ch=="fusion" else ("point","paired"):
            models[ch+"_"+mode]=RidgePolicy(data,y,ch,mode)
    constant=subset(data,data["profile"]=="constant")
    models["constant_only"]=RidgePolicy(constant,delta(constant),"fusion","point")
    for kind in ("speed","action_proxy"):
        feature,aux=auxiliary(data,kind)
        for mode in ("point","paired"):
            head=RidgePolicy(data,y,"fusion",mode,feature)
            head.aux=aux
            models[kind+"_"+mode]=head
    x=worlds(data);w=observation_weights(data)
    models["rgb_tree"]=tree(np.column_stack([x[k] for k in ("static","vision","multiflow")]),y,w)
    models["static_tree"]=tree(x["static"],y,w)
    return models


def predict(models,data):
    x=worlds(data)
    out={}
    for key,m in models.items():
        if key=="rgb_tree":d=m.predict(np.column_stack([x[k] for k in ("static","vision","multiflow")]))
        elif key=="static_tree":d=m.predict(x["static"])
        else:d=m.decision(x)
        out[key]=d.reshape(-1,2)
    return out
