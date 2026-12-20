"""Small CPU baselines on the original frozen D0-200 cache. NumPy only.

Fits three conditions and three initializations. Only training-log outcomes enter fitting or early
stopping. The validation trajectory table is consumed separately by replay.py.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "noisemap20-value-results/data"
NAMES = ("S", "R", "F", "W", "NC", "DAC", "TTC", "P")
MODES = ("intent", "trajectory", "rank")
TEMP = 0.12


def require(test, why):
    if not test:
        raise ValueError(why)


def at(ids, want):
    ids, want = np.asarray(ids), np.asarray(want)
    require(ids.ndim == want.ndim == 1 and len(set(ids)) == len(ids)
            and len(set(want)) == len(want), "duplicate or malformed row")
    order = ids.argsort()
    pos = np.searchsorted(ids[order], want)
    require((pos < len(ids)).all() and np.array_equal(ids[order[pos]], want), "missing row")
    return order[pos]


def read_shards(folder, tag, sha):
    train = tag == "train"
    fields = ("row", "x", "pi", "plans") if train else ("row", "x", "pi")
    pieces = []
    for rank in range(16):
        with np.load(folder / f"{tag}-{rank}.npz", allow_pickle=False) as d:
            require(d["sha"].item() == sha and d["keys"].tolist() == [631107,631117,631127],
                    "feature shard generator or key mismatch")
            pieces.append([d[k] for k in fields])
    doc = {k: np.concatenate(c) for k, c in zip(fields, zip(*pieces))}
    n = len(doc["row"])
    require(doc["x"].shape == (n,1752) and doc["pi"].shape == (n,8), "expected x and pi")
    require(all(np.isfinite(a).all() for a in doc.values()) and (doc["pi"] >= 0).all(), "features")
    np.testing.assert_allclose(doc["pi"].sum(1), 1., atol=1e-5, rtol=0)
    return doc


def design(p1):
    folder = p1 / "design"
    return tuple(np.load(folder / f"{k}.npy", allow_pickle=False) for k in ("group","split"))


def validate(y):
    require(y.shape[-1] == 9 and np.isfinite(y).all(), "invalid score layout")
    np.testing.assert_array_equal(y[...,7], (y[...,[1,2,4,5,6]] >= .999999).all(-1))
    np.testing.assert_allclose(y[...,0], y[...,1]*y[...,2] *
                               (5*y[...,3]+5*y[...,4]+2*y[...,5])/12, atol=1e-6, rtol=0)
    require(np.isin(y[...,8], np.arange(8)).all(), "executed class")


def arrays(root, p1):
    proof = json.loads((DATA/"fitting.json").read_bytes())["full"]
    folder = root / "full"
    d = read_shards(folder, "train", proof["generator"])
    ids = np.sort(d["row"])
    ii = at(d["row"], ids)
    g, split = design(p1)
    require(len(ids) == 8192 and (split[ids] == 0).all(), "training fold")
    logs = np.unique(g[ids])
    held = np.random.default_rng(416020).permutation(logs)[:round(len(logs)*.2)]
    mask = np.isin(g[ids], held)
    train, val = np.flatnonzero(~mask), np.flatnonzero(mask)
    for k, part in (("training_hash", train), ("validation_hash", val)):
        require(hashlib.sha256(ids[part].tobytes()).hexdigest() == proof[k], k)
    path = folder / "labels.npz"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == proof["labels"], "label hash")
    with np.load(path, allow_pickle=False) as a:
        require(a["sha"].item() == proof["generator"] and a["score"].shape == (8192,25,9),
                "label generator or layout")
        y = a["score"][at(a["row"], ids),:24].reshape(-1,3,8,9)
    validate(y)
    require(d["plans"].shape == (8192,25,8,3), "plan layout")
    p = d["plans"][ii,:24].reshape(-1,3,8,8,3)
    x = np.column_stack((d["x"][ii], d["pi"][ii]))
    return x, p, y, train, val, g[ids], proof["generator"]


def truth(y):
    s,nc,dac,pr,ttc,_,_,f,b = np.moveaxis(y,-1,0)
    return np.stack([s,s*f,f,f*(b==np.arange(8)),nc,dac,ttc,pr],-1).astype("f")


def inputs(x, p, mode, requests=None):
    # Absolute ego poses in metres/radians. No simulated/tracked pose as input.
    n, k, z, h, c = p.shape
    require((h,c) == (8,3) and x.shape == (n,1760), "batch layout")
    if requests is None:
        require(z == 8, "expected eight requests")
        requests = np.broadcast_to(np.arange(8),(n,k,8))
    require(requests.shape == (n,k,z) and requests.dtype.kind in "iu"
            and ((requests >= 0) & (requests < 8)).all(), "requested classes")
    cls = np.eye(8,dtype="f")[requests]
    pi = x[np.arange(n)[:,None,None],requests+1752][...,None]
    feat = [cls, pi]
    if mode != "intent":
        xy, a = p[...,:2], p[...,2]
        dx = np.diff(xy,axis=-2,prepend=np.zeros_like(xy[...,:1,:]))
        speed = 2*np.linalg.norm(dx,axis=-1)
        for v in (xy, np.sin(a), np.cos(a), dx, speed, np.diff(speed,axis=-1)):
            feat.append(v.reshape(n,k,z,-1))
    return np.concatenate(feat,axis=-1).astype("f")


def normalize(a, tr):
    v = a[tr].reshape(-1,a.shape[-1])
    return v.mean(0), np.maximum(v.std(0), 1e-4)


def norm(a, mu, sd):
    return ((a-mu)/sd).clip(-6,6).astype("f")


def soft(a, axis):
    x = np.exp(a-a.max(axis,keepdims=True))
    return x / x.sum(axis,keepdims=True)


def list_loss(score, target, axis):
    # Mean list KL, logits are bounded predictions divided by a fixed temperature.
    p, q = [soft(a/TEMP,axis) for a in (score,target)]
    n = p.size // p.shape[axis]
    return (q * (np.log(q)-np.log(p))).sum()/n, (p-q)/(TEMP*n)


def init(seed, dim):
    gen = np.random.default_rng(seed)
    def w(a,b):
        return (gen.standard_normal((a,b)) / np.sqrt(a)).astype("f")
    return [w(1536,64),np.zeros(64,"f"),w(64+224+dim,96),np.zeros(96,"f"),
            w(96,len(NAMES)),np.zeros(len(NAMES),"f")]


def forward(x, a, m, y=None, rank=False):
    u,b,w,c,v,d = m
    visual = np.tanh(x[:,:1536] @ u + b)
    state = np.column_stack([visual,x[:,1536:]])
    context = np.broadcast_to(state[:,None,None,:],a.shape[:3]+(state.shape[-1],))
    z = np.concatenate([context,a],-1).reshape(-1,w.shape[0])
    feat = np.tanh(z @ w + c)
    score = (1/(1+np.exp(-(feat @ v + d)))).reshape(a.shape[:3]+(len(NAMES),))
    if y is None:
        return score
    diff = score-y
    scale = np.array([1,.4,.4,.2,.3,.3,.3,.3],dtype="f") / np.prod(y.shape[:3]).item()
    loss = (diff**2 * scale).sum()
    grad = 2 * diff * scale
    if rank:
        for axis, alpha in ((2,.12),(1,.06)):
            l, g = list_loss(score[...,0],y[...,0],axis)
            loss += alpha*l
            grad[...,0] += alpha*g
    g = (grad*score*(1-score)).reshape(-1,len(NAMES))
    middle = (g @ v.T) * (1-feat**2)
    first = (middle @ w[:64].T).reshape(len(x),-1,64).sum(1)*(1-visual**2)
    grads = [x[:,:1536].T @ first,first.sum(0),z.T @ middle,middle.sum(0),
             feat.T @ g,g.sum(0)]
    return loss,grads


def fit(x, p, y, train, val, logs, mode, seed, epochs):
    require(mode in MODES and epochs > 0 and not set(logs[train]) & set(logs[val]), "split")
    x = x.astype("f")
    a = inputs(x, p, mode)
    mu, sd = normalize(x,train)
    center, scale = normalize(a,train)
    x, a = norm(x,mu,sd), norm(a,center,scale)
    targets = truth(y)
    m = init(seed,a.shape[-1])
    first, second = [[np.zeros_like(w) for w in m] for _ in range(2)]
    gen = np.random.default_rng(seed)
    best = float("inf")
    saved, history, step = {}, [], 0
    for epoch in range(1,epochs+1):
        idx = gen.permutation(train)
        for start in range(0,len(idx),128):
            ii = idx[start:start+128]
            loss, grads = forward(x[ii],a[ii],m,targets[ii],mode=="rank")
            require(np.isfinite(loss), "nonfinite loss")
            step += 1
            for i, g in enumerate(grads):
                first[i] = .9*first[i]+.1*g
                second[i] = .999*second[i]+.001*g*g
                m[i] -= .001*((first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step))+1e-8)
                              + .01*m[i])
        pred = np.concatenate([forward(x[q],a[q],m) for q in np.array_split(val, min(16,len(val)))])
        sq = (pred[...,0]-targets[val,...,0])**2
        err = float(np.mean([sq[logs[val]==g].mean() for g in np.unique(logs[val])]))
        history.append(err)
        if err < best:
            best, saved = err, {f"w{i}":u.copy() for i,u in enumerate(m)}
            saved["epoch"] = epoch
    require(saved and np.isfinite(best), "no model")
    return dict(**saved, mu=mu,sd=sd,center=center,scale=scale,mode=mode,seed=seed,curve=history)


def predict(doc,x,p,requests=None):
    a = norm(inputs(x,p,str(doc["mode"]),requests),doc["center"],doc["scale"])
    x = norm(x, doc["mu"], doc["sd"])
    return forward(x,a,[doc[f"w{i}"] for i in range(6)])


def choose(models, x, plans, requests):
    """Post-generation inference. x [N,1760], plans [N,K,8,3], requests [N,K].
    Return selected indices, unmodified trajectories and candidate predictions.
    No trajectory is generated by this function.
    """
    require(plans.ndim == 4 and plans.shape[:2] == requests.shape and plans.shape[1] > 0
            and np.isfinite(plans).all() and np.isfinite(x).all(), "inputs")
    preds = [predict(m,x,plans[:,None],requests[:,None])[:,0] for m in models]
    require(len(preds) > 0 and np.isfinite(preds).all(), "prediction")
    scores = np.mean(preds,0)
    idx = scores[...,0].argmax(1)
    return idx,plans[np.arange(len(idx)),idx],scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("archive","p1","dest"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--epochs",type=int,default=24)
    args = parser.parse_args()
    data = arrays(args.archive,args.p1)
    args.dest.mkdir(parents=True,exist_ok=False)
    for mode in MODES:
        for seed in (19,37,71):
            q = fit(*data[:-1],mode,seed,args.epochs)
            np.savez(args.dest/f"{mode}-{seed}.npz",**q,sha=data[-1])
            print(mode,seed,q["epoch"],min(q["curve"]),flush=True)
