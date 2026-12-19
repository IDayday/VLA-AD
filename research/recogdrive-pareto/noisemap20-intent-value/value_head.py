"""Optional frozen-generator probe. Use the existing server environment for collect and fit.

Collect an eight-action payoff table on official train logs only. The cached 192-d
features are the inputs to the existing final linear router layer. Ridge regression
changes only that layer. Outputs are utilities, not categorical probability logits.
Use the exported evaluation checkpoint for argmax only, never to resume training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np

from audit_cache import require, check_scores
from swap_router import archive, publish, digest, HEAD


def select(design, n, seed):
    split, group = [np.load(design/(k+".npy"),allow_pickle=False) for k in ("split","group")]
    require(split.ndim==1 and split.shape==group.shape and np.isin(split,[0,1]).all(), "split shape")
    require(not set(group[split==0]) & set(group[split==1]),"split leakage")
    rows = np.flatnonzero(split==0)
    require(0<n<=len(rows),"invalid training size")
    return np.random.default_rng(seed).permutation(rows)[:n]


def checked_rows(design,n,seed):
    ids = select(design,n,seed)
    require(len(np.load(design/"split.npy"))==103288,"unexpected bank")
    return ids


def meta(a):
    return dict(arm=a.arm,epoch=a.epoch,seed=a.seed,n=a.n,draws=a.draws,
                selection_seed=a.selection_seed,keys=list(range(a.start,a.start+a.draws)))


def load_state(a):
    import torch
    ck, sha = archive(Path(os.environ["P1"]),a.arm,a.seed,a.epoch)
    obj = torch.load(ck,weights_only=False,map_location="cpu")
    require(obj["epoch"]==a.epoch-1 and obj["global_step"]==665*a.epoch,
            "unexpected epoch")
    return obj["state_dict"],sha


def collect(a):
    import torch
    import curve
    from intent_model import create
    state,sha=load_state(a)
    ids=checked_rows(curve.D,a.n,a.selection_seed)
    tokens=np.load(curve.NAV/"tokens.npy",allow_pickle=False)
    require(len(tokens)==103288,"wrong token count")
    signature=Path(os.environ["FEATURE_LOCAL"])/"complete"
    if signature.exists():
        require(signature.read_text().strip()==hashlib.sha256(tokens.tobytes()).hexdigest(),
                "feature token order mismatch")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    agent=create(a.arm,"stage2")
    agent.load_state_dict({k.removeprefix("agent."):v for k,v in state.items()},strict=True)
    agent.cuda().eval()
    args=meta(a)
    hidden,plans=[],[]
    def grab(_,inputs):
        hidden.append(inputs[0].detach().float().cpu().numpy().copy())
    handle=agent.action_head.route[3].register_forward_pre_hook(grab)
    try:
        with torch.inference_mode():
            for j,i in enumerate(ids):
                token=str(tokens[i])
                x=curve.read(i,token)
                p,pi=curve.run(agent,x,token,args["keys"],0,j==0)
                require(p.shape==(8*a.draws+1,8,3) and len(hidden)==j+1,"curve layout")
                # curve.run appends one solo draw. Do not score or fit it.
                plans.append(p[:-1])
                if (j+1)%128==0:
                    print("collected",j+1,flush=True)
    finally:
        handle.remove()
    hidden=np.concatenate(hidden)
    require(hidden.shape==(a.n,192) and np.isfinite(hidden).all(),"bad features")
    with (a.work/"proposals.npz").open("xb") as out:
        np.savez(out,meta=json.dumps(args),sha=sha,ids=ids,hidden=hidden,plans=np.stack(plans))


def score(a):
    # Separate process from CUDA collection, reusing the existing V1 scoring code.
    import multiprocessing as mp
    import score_curve as sc
    with np.load(a.work/"proposals.npz",allow_pickle=False) as d:
        args=json.loads(str(d["meta"]))
        ids,h,p,sha=d["ids"],d["hidden"],d["plans"],str(d["sha"])
    require(args==meta(a),"wrong input arguments")
    np.testing.assert_array_equal(ids,checked_rows(sc.root/"design",a.n,a.selection_seed))
    tokens=np.load(Path(os.environ["NAV8"])/"tokens.npy",allow_pickle=False)
    require(all(sc.rows[i]["token"]==tokens[i] for i in ids),"scoring order mismatch")
    require(p.shape==(a.n,8*a.draws,8,3) and np.isfinite(p).all(),"bad plans")
    with mp.get_context("fork").Pool(a.workers,initializer=sc.replay.init) as pool:
        r=pool.map(sc.work,zip(ids,p),chunksize=2)
    s,f,y=[np.stack([u[j] for u in r]) for j in range(3)]
    check_scores(s,f)
    with (a.work/"returns.npz").open("xb") as out:
        np.savez(out,meta=json.dumps(args),sha=sha,ids=ids,hidden=h,
                 scores=s.reshape(a.n,a.draws,8,7),F=f.reshape(a.n,a.draws,8),
                 executed=y.reshape(a.n,a.draws,8))


def targets(s,f,y):
    require(s.ndim==4 and s.shape[2:]==(8,7) and f.shape==s.shape[:-1]==y.shape,
            "expected scene x replicate x request")
    check_scores(s,f)
    require(np.isin(y,np.arange(8)).all(),"invalid executions")
    return {k:v.mean(1) for k,v in {
        "PDMS":s[...,0], "R":f*s[...,0], "F":f, "match":f*(y==np.arange(8))
    }.items()}


def ridge(h,t,alpha):
    # Minimize mean squared utility error + alpha times squared standardized weights.
    x,t=np.asarray(h,float),np.asarray(t,float)
    require(x.ndim==2 and t.shape==(len(x),8) and len(x)>0 and alpha>0 and
            np.isfinite(x).all() and np.isfinite(t).all(),"invalid ridge inputs")
    mu=x.mean(0)
    sd=x.std(0)
    sd[sd<1e-6]=1
    z=(x-mu)/sd
    w=np.linalg.solve(z.T@z/len(z)+alpha*np.eye(z.shape[1]), z.T@(t-t.mean(0))/len(z))
    w=w/sd[:,None]
    return w.T,t.mean(0)-mu@w


def fit(a):
    import torch
    state,sha=load_state(a)
    ids=checked_rows(Path(os.environ["P1"])/"design",a.n,a.selection_seed)
    with np.load(a.work/"returns.npz",allow_pickle=False) as d:
        require(json.loads(str(d["meta"]))==meta(a) and str(d["sha"])==sha,"different model or run")
        np.testing.assert_array_equal(ids,d["ids"])
        h=d["hidden"]
        t=targets(d["scores"],d["F"],d["executed"])
    require(h.shape==(a.n,192),"wrong feature dimension")
    w,b=ridge(h,t[a.target],a.alpha)
    other=dict(state)
    for suffix,v in [("weight",w),("bias",b)]:
        k=HEAD+"route.3."+suffix
        other[k]=torch.as_tensor(v,dtype=state[k].dtype)
    out=a.work/("fit-"+a.target+".ckpt")
    info=dict(**meta(a),source_sha=sha,objective=a.target,ridge=a.alpha,
              mode="one argmax request only, no probability interpretation")
    publish(state,other,out,info)
    print(json.dumps(dict(**info,checkpoint_sha=digest(out),scored=a.n*a.draws*8)))


def self_test():
    from tempfile import TemporaryDirectory
    rng=np.random.default_rng(51)
    h=rng.normal(size=(80,5))
    h[:,0]=1.
    t=h@rng.normal(size=(5,8))
    w,b=ridge(h,t,1e-9)
    np.testing.assert_allclose(h@w.T+b,t,atol=1e-6)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        np.save(path/"split.npy",[0,0,1,1])
        np.save(path/"group.npy",[0,0,1,1])
        assert set(select(path,2,3))=={0,1}
        np.save(path/"group.npy",[0,0,0,1])
        try:
            select(path,2,3)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted shared log")
    s=np.ones((3,2,8,7))
    f=np.ones(s.shape[:-1],bool)
    s[:,0,1,6]=0
    f[:,0,1]=False
    y=np.zeros_like(f,int)
    tbl=targets(s,f,y)
    assert (tbl["PDMS"]==1).all() and (tbl["R"][:,1]==.5).all()
    assert (tbl["match"][:,1]==0).all() and (tbl["match"][:,0]==1).all()
    print("PASS: frozen feature ridge, train-only split, failures retained and request outcomes")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["collect","score","fit","self-test"])
    ap.add_argument("--work",type=Path)
    ap.add_argument("--arm",choices=["D0","D10"],default="D0")
    ap.add_argument("--epoch",type=int,default=20)
    ap.add_argument("--seed",type=int,default=19)
    ap.add_argument("--selection-seed",type=int,default=1729)
    ap.add_argument("--start",type=int,default=401)
    ap.add_argument("--n",type=int,default=2048)
    ap.add_argument("--draws",type=int,default=2)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--alpha",type=float,default=.1)
    ap.add_argument("--target",choices=["R","PDMS"],default="R")
    a=ap.parse_args()
    if not __debug__ or min(a.n,a.draws,a.workers,a.epoch)<1 or a.start<300:
        ap.error("Use positive sizes, training noise keys >=300 and no -O")
    if a.stage=="self-test":
        self_test()
    elif not a.work or not a.work.is_dir():
        ap.error("--work must be an existing private directory")
    else:
        {"collect":collect,"score":score,"fit":fit}[a.stage](a)
