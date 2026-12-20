"""Decision training on the fixed fc35ede training table. No teacher scores at deployment."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'noisemap20-selector'
# Keep the simulator's 'replay' name and sys.path untouched in the live worker.
SPEC = importlib.util.spec_from_file_location('frozen_ranker', OLD/'ranker.py')
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)
SEEDS = (19, 37, 71)
ARMS = ('mse', 'rank', 'direct')
KINDS = ('one', 'pool')
TEMP = .12
STRENGTH = .2


def loss_of_choice(scores, true, arm, tau=TEMP):
    """Return row losses and per-row derivatives wrt scores in [0,1]."""
    base.require(tau > 0 and scores.shape == true.shape and scores.ndim == 2, 'list shape')
    p = base.soft(scores/tau, 1)
    if arm == 'direct':
        chosen = (p*true).sum(1,keepdims=True)
        return true.max(1)-chosen[:,0], p*(chosen-true)/tau
    if arm == 'rank':
        q = base.soft(true/tau,1)
        return (q*(np.log(q)-np.log(p))).sum(1), (p-q)/tau
    base.require(arm == 'mse','unknown arm')
    return np.zeros(len(true)),np.zeros_like(scores)


def decision_step(x,a,m,y,weight,arm):
    """Shared pointwise supervision plus optional score-list loss, equal training cost."""
    u,b,w,c,v,d = m
    h = np.tanh(x[:,:1536] @ u+b)
    ctx = np.column_stack([h,x[:,1536:]])
    z = np.concatenate([np.broadcast_to(ctx[:,None], (*a.shape[:2],ctx.shape[1])),a],2)
    z = z.reshape(-1,w.shape[0])
    hidden = np.tanh(z@w+c)
    out = (1/(1+np.exp(-(hidden@v+d)))).reshape(y.shape)
    diff = out-y
    scale = np.asarray([1,.4,.4,.2,.3,.3,.3,.3],dtype='f')/a.shape[1]
    l,ds = loss_of_choice(out[...,0],y[...,0],arm)
    loss = np.mean(weight*((diff*diff*scale).sum((1,2))+STRENGTH*l))
    grad = 2*scale*diff
    grad[...,0] += STRENGTH*ds
    g = (grad*(weight[:,None,None]/len(weight))*out*(1-out)).reshape(-1,len(d))
    mid = (g@v.T)*(1-hidden**2)
    first = (mid@w[:h.shape[1]].T).reshape(len(x),-1,h.shape[1]).sum(1)*(1-h*h)
    return loss,[x[:,:1536].T@first, first.sum(0),z.T@mid,mid.sum(0),hidden.T@g,g.sum(0)]


def equal_weights(logs):
    _,ii,n = np.unique(logs,return_inverse=True,return_counts=True)
    return (len(logs)/(len(n)*n[ii])).astype('f')


def pair_indices(order):
    """Three distinct keys per class. Build a balanced two-per-class K16 training list."""
    n = len(order)
    z = np.repeat(np.arange(8),2)
    return np.arange(n)[:,None],order[:,:,:2].reshape(n,16),z


def prepare(x,p,y,kind,tr):
    # For one-call routing we do not condition on any planned pose, key or future feature.
    target = base.truth(y)
    if kind=='one':
        a = base.inputs(x,np.zeros_like(p[:,:1]),'intent')[:,0]
        target = target.mean(1)
    else:
        a = base.inputs(x,p,'trajectory')
    mu,sd = base.normalize(x,tr)
    center,scale = base.normalize(a,tr)
    return (base.norm(x,mu,sd),base.norm(a,center,scale),target,
            dict(mu=mu,sd=sd,center=center,scale=scale,mode='intent' if kind=='one' else 'trajectory'))


def validate_model(x,a,y,group,m,kind):
    """Stop on log-equal held-out hard top-1 PDMS. Also track MSE for a separate control."""
    pred = np.concatenate([
        base.forward(x[i:i+64],a[i:i+64,None] if kind=='one' else a[i:i+64],m)[...,0]
        for i in range(0,len(x),64)])
    truth = y[...,0]
    row = np.arange(len(x))
    if kind=='one':
        pred = pred[:,0]
        selected = truth[row,pred.argmax(1)]
    else:
        # Locked permutations. Each validation candidate is included exactly twice.
        order = np.random.default_rng(2317).random((len(x),8,3)).argsort(-1)
        selected = []
        for i in range(3):
            ix = pair_indices(np.roll(order,i,axis=2))
            selected.append(truth[ix][row,pred[ix].argmax(1)])
        selected = np.mean(selected,0)
    sq = ((truth-pred)**2).reshape(len(x),-1).mean(1)
    wt = equal_weights(group)
    return float(np.mean(wt*selected)),float(np.mean(wt*sq))


def fit(prepared,tr,va,logs,arm,seed,epochs,kind):
    x,a,y,metadata = prepared
    base.require(not set(logs[tr]) & set(logs[va]) and epochs>0,'split')
    rng = np.random.default_rng(seed)
    m = base.init(seed,a.shape[-1])
    mom,var = [[np.zeros_like(w) for w in m] for _ in range(2)]
    wt = np.zeros(len(x),'f')
    wt[tr] = equal_weights(logs[tr])
    curve,step,best = [],0,{}
    for epoch in range(1,epochs+1):
        idx = rng.permutation(tr)
        for start in range(0,len(idx),128):
            j = idx[start:start+128]
            aa,yy = a[j],y[j]
            if kind=='pool':
                ix = pair_indices(rng.random((len(j),8,3)).argsort(-1))
                aa,yy = aa[ix],yy[ix]
            loss,grads = decision_step(x[j],aa,m,yy,wt[j],arm)
            base.require(np.isfinite(loss),'loss')
            step += 1
            for i,g in enumerate(grads):
                mom[i] = .9*mom[i]+.1*g
                var[i] = .999*var[i]+.001*g*g
                m[i] -= .001*((mom[i]/(1-.9**step))/(np.sqrt(var[i]/(1-.999**step))+1e-8)+.01*m[i])
        score,mse = validate_model(x[va],a[va],y[va],logs[va],m,kind)
        base.require(np.isfinite([score,mse]).all(),'validation')
        curve.append([score,mse])
        for rule,key in [('top1',(score,-mse)),('error',(-mse,score))]:
            if rule not in best or key>best[rule][0]:
                ck = {f'w{i}':v.copy() for i,v in enumerate(m)}
                best[rule] = (key,dict(**metadata,**ck,epoch=epoch,seed=seed,arm=arm,kind=kind,rule=rule))
    return {k:dict(**b,curve=curve) for k,(_,b) in best.items()}


class Planner:
    """Load locked heads only. This object does not open any scene or trajectory labels."""
    def __init__(self,model_folder,arm):
        base.require(arm in ARMS,'unknown arm')
        self.folder,self.arm,self.models = Path(model_folder),arm,{}
        self.expected = json.loads((base.DATA/'fitting.json').read_bytes())['full']['generator']

    def get(self,kind):
        if kind not in self.models:
            docs = []
            for seed in SEEDS:
                with np.load(self.folder/f'{kind}-{self.arm}-{seed}.npz',allow_pickle=False) as a:
                    d = dict(a)
                base.require(d['kind']==kind and d['sha']==self.expected and d['seed']==seed
                             and d['arm']==self.arm and d['rule']==self.folder.name, 'checkpoint')
                docs.append(d)
            self.models[kind] = docs
        return self.models[kind]

    def intent(self,x):
        base.require(x.ndim==2 and x.shape[1]==1760 and np.isfinite(x).all(),'observations')
        dummy = np.zeros((len(x),1,8,8,3),'f')  # shape only, intent mode reads no coordinates
        v = [base.predict(m,x,dummy)[:,0,:,0] for m in self.get('one')]
        base.require(np.isfinite(v).all(),'intent values')
        return np.mean(v,0).argmax(1)

    def choose(self,x,plans,requests):
        return base.choose(self.get('pool'),x,plans,requests)[0]


def train(root,p1,out,epochs):
    x,p,y,tr,va,logs,sha = base.arrays(root,p1)
    out.mkdir(parents=True,exist_ok=False)
    for rule in ('top1','error'):
        (out/rule).mkdir()
    for kind in KINDS:
        prepared = prepare(x,p,y,kind,tr)
        for seed in SEEDS:
            for arm in ARMS:
                docs = fit(prepared,tr,va,logs,arm,seed,epochs,kind)
                for rule,d in docs.items():
                    np.savez(out/rule/f'{kind}-{arm}-{seed}.npz',**d,sha=sha)
                    print(kind,arm,seed,rule,d['epoch'],d['curve'][d['epoch']-1],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('archive','p1','dest'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--epochs',type=int,default=24)
    args = parser.parse_args()
    train(args.archive,args.p1,args.dest,args.epochs)
