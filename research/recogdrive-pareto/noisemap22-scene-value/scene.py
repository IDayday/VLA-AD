"""Fixed D0. Matched NumPy value heads on a mean or a sequence of VLM states."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import segments

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "noisemap21-direct-value"))
import optimize as op
base = op.base
require = base.require
ARMS = tuple(f"{a}_{b}" for a in ("global","token") for b in ("mse","direct","part")) + ("state_mse",)
B, D = 28, 48


def deficits(y):
    """Additive losses in the archived V1 formula, before averaging over noise."""
    s,n,c,p,t,h = np.moveaxis(y[...,:6],-1,0)
    g = n*c
    a = np.stack([1-g, g*(1-p)*5/12, g*(1-t)*5/12, g*(1-h)*2/12],-1)
    np.testing.assert_allclose(s+a.sum(-1),1,atol=2e-6,rtol=0)
    return a.astype("f")


def fit_projection(blocks,tr):
    # Remove the same-frame mean, then fixed prompt-position offsets. No evaluation rows.
    rng = np.random.default_rng(3207)
    sample = rng.choice(tr,min(1024,len(tr)),replace=False)
    r = blocks[sample].copy()
    r -= r.mean(1,keepdims=True)
    off = r.mean(0)
    r -= off
    r = r.reshape(-1,r.shape[-1])
    cov = r.T @ r / len(r)
    vals, vec = np.linalg.eigh(cov.astype(float))
    scale = np.sqrt(np.maximum(vals[-D:],1.e-6))
    return dict(off=off,proj=(vec[:,-D:]/scale).astype("f"))


def bank(x,blocks,doc,source):
    """x is train-normalized. Global control regroups existing channels, adds no information."""
    if source=="state":
        return np.zeros((len(x),B,D),"f")
    if source=="global":
        ids = np.random.default_rng(891).permutation(1536)[:B*D]
        return x[:,ids].reshape(len(x),B,D)
    require(source=="token" and blocks.shape==(len(x),B,1536),"segment layout")
    out = np.empty((len(x),B,D),"f")
    for i in range(0,len(x),128):
        b = blocks[i:i+128]
        r = b-b.mean(1,keepdims=True)-doc["off"]
        out[i:i+len(b)] = (r @ doc["proj"]).clip(-6,6)
    require(np.isfinite(out).all(),"segment values")
    return out


def strip(x,a,source):
    # Keep only measured history/status/command, class and (if allowed) proposals.
    # The learned route hidden state, prior vector AND per-request prior must all go.
    if source=="state":
        x = x.copy()
        x[:,:1536] = 0
        x[:,1560:] = 0
        a = a.copy()
        a[...,8] = 0
    return x,a


def init(seed,width):
    u,b,w,c,v,d = base.init(seed,width)
    rng = np.random.default_rng(4711+seed)
    def wt(n,m):
        return (rng.standard_normal((n,m))/np.sqrt(n)).astype("f")
    # Candidate-dependent key weights and absolute sequence-position logits.
    return [u,b,w,c,v,d,wt(width,D+B),wt(D,96)*.25,wt(96,4),np.zeros(4,"f")]


def compute(m,x,a,mem,target=None,weight=None,objective="mse"):
    """All options are independently scored, with exactly one shared memory per observation."""
    u,b,w,c,v,d,q,e,f,l = m
    n,k,_ = a.shape
    h = np.tanh(x[:,:1536] @ u+b)
    ctx = np.column_stack([h,x[:,1536:]])
    flat = np.concatenate([np.broadcast_to(ctx[:,None],(n,k,ctx.shape[-1])),a],2).reshape(n*k,-1)
    query = a @ q
    t = query[:,:,:D] @ mem.swapaxes(1,2) / (D**.5) + query[:,:,D:]
    attn = base.soft(t,2)
    pooled = (attn @ mem).reshape(n*k,D)
    mid = np.tanh(flat@w+c+pooled@e)
    pred = (1/(1+np.exp(-(mid@v+d)))).reshape(n,k,8)
    if target is None:
        return pred[...,0]

    require(objective in ("mse","direct","part"),"unknown objective")
    diff = pred-target[...,:8]
    scale = np.array([1,.4,.4,.2,.3,.3,.3,.3],"f")
    loss = (scale*diff**2).sum((1,2))/k
    gp = 2*scale*diff/k
    df,dl,aux = np.zeros_like(f),np.zeros_like(l),np.zeros_like(mid)
    if objective=="direct":
        reg,grad = op.loss_of_choice(pred[...,0],target[...,0],"direct")
        loss += op.STRENGTH*reg
        gp[...,0] += op.STRENGTH*grad
    if objective=="part":
        # Predicted nonnegative deficits sum to 1-S, including on zero-score examples.
        share = base.soft(mid@f+l,1).reshape(n,k,4)
        total = 1-pred[...,:1]
        err = total*share-target[...,8:]
        loss += .5*(err**2).sum((1,2))/k
        gp[...,0] -= (err*share).sum(-1)/k
        dlgt = err*total/k
        dz = share*(dlgt-(share*dlgt).sum(-1,keepdims=True))
        dz = (dz*weight[:,None,None]/n).reshape(-1,4)
        df,dl,aux = mid.T@dz,dz.sum(0),dz@f.T
    dp = (gp*pred*(1-pred)*weight[:,None,None]/n).reshape(-1,8)
    dm = (dp@v.T+aux)*(1-mid**2)
    dh = (dm@w[:h.shape[1]].T).reshape(n,k,-1).sum(1)*(1-h*h)
    da = (dm@e.T).reshape(n,k,D) @ mem.swapaxes(1,2)
    dt = attn*(da-(da*attn).sum(-1,keepdims=True))
    dq = np.concatenate([dt@mem/(D**.5),dt],2)
    return np.mean(loss*weight),[x[:,:1536].T@dh,dh.sum(0),flat.T@dm,dm.sum(0),
                                 mid.T@dp,dp.sum(0),a.reshape(n*k,-1).T@dq.reshape(n*k,D+B),
                                 pooled.T@dm,df,dl]


def validation(pred,truth,logs,kind):
    rows = np.arange(len(pred))
    if kind=="one":
        picked = truth[rows,pred.argmax(1)]
    else:
        pred,truth = (a.reshape(-1,3,8) for a in (pred,truth))
        order = np.random.default_rng(2317).random((len(pred),8,3)).argsort(-1)
        choices = []
        for i in range(3):
            ix = op.pair_indices(np.roll(order,i,axis=2))
            choices.append(truth[ix][rows,pred[ix].argmax(1)])
        picked = np.mean(choices,0)
    wt = op.equal_weights(logs)
    return float(wt@picked/len(wt)),float(wt@((pred-truth)**2).reshape(len(wt),-1).mean(1)/len(wt))


def fit(x,a,y,mem,tr,va,logs,arm,kind,seed,epochs):
    require(arm in ARMS and kind in op.KINDS and epochs>0,"fit config")
    require(not set(logs[tr]) & set(logs[va]),"split")
    source,objective = arm.split("_")
    x,a = strip(x,a,source)
    rng = np.random.default_rng(seed)
    m = init(seed,a.shape[-1])
    mo,vr = [[np.zeros_like(q) for q in m] for _ in range(2)]
    wt = np.zeros(len(x),"f")
    wt[tr] = op.equal_weights(logs[tr])
    curve,step,best = [],0,None
    for epoch in range(1,epochs+1):
        ix = rng.permutation(tr)
        total = 0.
        for i in range(0,len(tr),128):
            j = ix[i:i+128]
            aa,yy = a[j],y[j]
            if kind=="pool":
                pick = op.pair_indices(rng.random((len(j),8,3)).argsort(-1))
                aa,yy = aa[pick],yy[pick]
            loss,gs = compute(m,x[j],aa,mem[j],yy,wt[j],objective)
            total += len(j)*float(loss)
            step += 1
            for r,g in enumerate(gs):
                mo[r] = .9*mo[r]+.1*g
                vr[r] = .999*vr[r]+.001*g*g
                m[r] -= .001*((mo[r]/(1-.9**step))/(np.sqrt(vr[r]/(1-.999**step))+1e-8)+.01*m[r])
        preds = []
        for i in range(0,len(va),64):
            j = va[i:i+64]
            preds.append(compute(m,x[j],a[j].reshape(len(j),-1,a.shape[-1]),mem[j]))
        score,err = validation(np.concatenate(preds),y[va,...,0],logs[va],kind)
        require(np.isfinite([score,err,total]).all(),"nonfinite training")
        curve.append([score,err,total/len(tr)])
        if best is None or (score,-err)>best:
            best = score,-err
            ck = {f"m{i}":w.copy() for i,w in enumerate(m)}
            chosen = epoch
    return dict(**ck,curve=curve,epoch=chosen,arm=arm,kind=kind,seed=seed)


def train(root,p1,out,arms,epochs=24):
    x,p,y,tr,va,logs,sha = base.arrays(root,p1)
    out.mkdir(parents=True,exist_ok=True)
    if any(s.startswith("token_") for s in arms):
        with np.load(root/"full/labels.npz",allow_pickle=False) as a:
            ids = np.sort(a["row"])
        blocks = segments.read(out.parent/"train.npz",ids,x)
        projection = fit_projection(blocks,tr)
    else:
        blocks,projection = None,{}
    extras = deficits(y)
    banks = {}
    for kind in op.KINDS:
        xx,aa,yy,meta = op.prepare(x,p,y,kind,tr)
        target = np.concatenate([yy,extras.mean(1) if kind=="one" else extras],-1)
        for arm in arms:
            source = arm.split("_")[0]
            if source not in banks:
                banks[source] = bank(xx,blocks,projection,source)
            for seed in op.SEEDS:
                dest = out/f"{kind}-{arm}-{seed}.npz"
                ck = fit(xx,aa,target,banks[source],tr,va,logs,arm,kind,seed,epochs)
                with dest.open("xb") as f:
                    np.savez(f,**ck,**meta,**(projection if source=="token" else {}),sha=sha)
                print(dest.name,ck["epoch"],ck["curve"][ck["epoch"]-1],flush=True)


class Predictor:
    """Deployment interface. No simulator, future information, evaluation labels or token IDs."""
    def __init__(self,models,arm,kind):
        require(arm in ARMS and kind in op.KINDS,"head")
        self.arm,self.kind,self.source = arm,kind,arm.split("_")[0]
        self.heads = []
        h = hashlib.sha256()
        from live import FROZEN
        for seed in op.SEEDS:
            path = Path(models)/f"{kind}-{arm}-{seed}.npz"
            h.update(path.read_bytes())
            with np.load(path,allow_pickle=False) as f:
                d = dict(f)
            require(d["kind"]==kind and d["arm"]==arm and d["seed"]==seed and d["sha"]==FROZEN,"weights")
            if self.heads:
                for k in ("center","scale","mu","sd","proj","off"):
                    if k in d:
                        np.testing.assert_array_equal(d[k],self.meta[k])
            else:
                self.meta = d
            self.heads.append([d[f"m{i}"] for i in range(10)])
        self.signature = h.hexdigest()

    def scores(self,x,blocks,plans=None,requests=None):
        d = self.meta
        n = len(x)
        require(x.shape==(n,1760) and np.isfinite(x).all(),"observations")
        if self.kind=="one":
            require(plans is None and requests is None,"one call must not see proposals")
            p,z = np.zeros((n,1,8,8,3),"f"),None
        else:
            require(plans.shape==(n,16,8,3) and requests.shape==(n,16) and np.isfinite(plans).all(),"pool")
            p,z = plans[:,None],requests[:,None]
        a = base.norm(base.inputs(x,p,str(d["mode"]),z)[:,0],d["center"],d["scale"])
        xx,aa = strip(base.norm(x,d["mu"],d["sd"]),a,self.source)
        mem = bank(xx,blocks,d,self.source)
        v = np.mean([compute(m,xx,aa,mem) for m in self.heads],axis=0)
        require(np.isfinite(v).all(),"values")
        return v


def build(root,p1,out):
    x,*_ = base.arrays(root,p1)
    out.mkdir(parents=True,exist_ok=True)
    with np.load(root/"full/labels.npz",allow_pickle=False) as f:
        ids = np.sort(f["row"])
    segments.build(os.environ["FEATURE_LOCAL"],os.environ["NAV8"],ids,x,out/"train.npz")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=["build","fit"])
    ap.add_argument("paths",type=Path,nargs=3,metavar="PATH")
    ap.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args = ap.parse_args()
    root,p1,out = args.paths
    if args.stage=="build":
        build(root,p1,out)
    else:
        train(root,p1,out/"models",args.arms)
