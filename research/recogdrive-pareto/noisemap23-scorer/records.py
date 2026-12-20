"""Read the upstream D0 archives. No simulator imports or row identifiers in network inputs."""
import hashlib
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import bank
import expand

base = expand.base
check = base.require


class Frames:
    def __init__(self,local,nav8):
        self.root = Path(local)
        tokens = np.load(Path(nav8)/"tokens.npy",allow_pickle=False)
        self.digest = hashlib.sha256(tokens.tobytes()).hexdigest()
        check(self.digest==(self.root/"complete").read_text().strip(),"feature signature")
        self.n = len(tokens)
        check(self.n==103288 and (self.root/"vision.dat").stat().st_size==self.n*2800*1536*2
              and (self.root/"small.dat").stat().st_size==self.n*24*4,"VLM cache shape")
        self._open()

    def _open(self):
        self.vision = np.memmap(self.root/"vision.dat",dtype=np.uint16,mode="r",shape=(self.n,2800,1536))
        self.state = np.memmap(self.root/"small.dat",dtype=np.float32,mode="r",shape=(self.n,24))

    def __getstate__(self):
        return {k:v for k,v in vars(self).items() if k not in ("vision","state")}

    def __setstate__(self,values):
        self.__dict__.update(values)
        self._open()

    def __call__(self,row):
        check(0<=row<self.n,"row")
        # int16 reinterprets bfloat16 bits, including on torch versions without uint16.
        x = torch.from_numpy(self.vision[row].copy().view(np.int16)).view(torch.bfloat16)
        small = self.state[row]
        # Match intent_model.route history/status/command, not small.dat history/command/status.
        state = np.concatenate([small[:12],small[16:],small[12:16]])
        return x,torch.from_numpy(state)

    def verify(self,ids,x):
        for i in np.linspace(0,len(ids)-1,min(8,len(ids)),dtype=int):
            tokens,state = self(ids[i])
            np.testing.assert_allclose(tokens.float().mean(0).numpy(),x[i,:1536],rtol=5e-5,atol=1e-4)
            np.testing.assert_allclose(state.numpy(),x[i,1536:1560],rtol=0,atol=1e-6)


def weights(logs):
    _,ii,count = np.unique(logs,return_inverse=True,return_counts=True)
    return (len(logs)/(len(count)*count[ii])).astype("f")


def slots(i,iteration,seed):
    # 2 entries per class, randomized key order. Three rotations cover every pair.
    order = np.random.default_rng([seed,int(i),iteration//3]).random((8,3)).argsort(1)
    return np.roll(order,iteration%3,axis=1)[:,:2].reshape(16),np.repeat(np.arange(8),2)


class Rows(Dataset):
    def __init__(self,frames,ids,logs,p=None,y=None,store=None,seed=19,bank_k=16):
        self.frames,self.ids,self.logs,self.seed = frames,ids,logs,seed
        self.w = weights(logs)
        self.p,self.y,self.store,self.bank_k = p,y,store,bank_k
        check(len(set(ids))==len(ids)==len(logs)>0,"rows")
        if p is None:
            check(y is None and store is not None,"bank missing")
        else:
            check(p.shape==(len(ids),3,8,8,3) and y.shape==(len(ids),3,8,9),"D0 layout")
            base.validate(y)
            check(np.isfinite(p).all() and y[...,:7].min()>=0 and y[...,:7].max()<=1.00001,"V1 labels")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,index):
        i,epoch = index if isinstance(index,tuple) else (index,0)
        r = self.ids[i]
        x,state = self.frames(r)
        out = dict(tokens=x,state=state,weight=self.w[i])
        if self.p is not None:
            ix = slots(r,epoch,self.seed)
            out.update(plans=self.p[i][ix].astype("f"),label=self.y[i][ix][...,:7].astype("f"),
                       value=self.y[i,...,0].mean(0).astype("f"))
        if self.store is not None:
            plans,y = self.store.sample(r,self.bank_k,self.seed+epoch)
            if self.p is None:
                out.update(plans=plans,label=y)
            else:
                out.update(aux=plans,aux_label=y)
        return out


def datasets(a):
    root,p1 = Path(os.environ["NEW"]),Path(os.environ["P1"])
    frames = Frames(os.environ["FEATURE_LOCAL"],os.environ["NAV8"])
    x,p,y,tr,va,g,sha = base.arrays(root,p1)
    with np.load(root/"full/labels.npz",allow_pickle=False) as f:
        ids = np.sort(f["row"])
    fit,all_train,held = bank.training_rows(p1)
    np.testing.assert_array_equal(ids[tr],fit)
    np.testing.assert_array_equal(ids[va],held)
    frames.verify(ids,x)
    valid = Rows(frames,ids[va],g[va],p[va],y[va],seed=2317)
    ids,p,y,g = ids[tr],p[tr],y[tr],g[tr]
    if a.extra:
        ri,xi,pi,yi,gi = expand.extra(a.extra_dir,root,p1,a.extra)
        frames.verify(ri,xi)
        ids,p,y,g = [np.concatenate([u,v]) for u,v in ((ids,ri),(p,pi),(y,yi),(g,gi))]
    check(not set(valid.logs)&set(g) and np.isin(ids,all_train).all(),"validation leak")
    stage = None
    if a.pre_steps:
        chosen = all_train if a.source=="wide" else fit
        logs = base.design(p1)[0][chosen]
        check(not set(logs)&set(valid.logs),"bank overlap")
        if a.source=="repeat":
            check(a.extra==0,"repeat uses the original D0 rows")
            stage = Rows(frames,ids,g,p,y,seed=a.seed)
        else:
            lib = bank.Bank(os.environ["NAV8"],p1,os.environ["HIGH"],chosen)
            stage = Rows(frames,chosen,logs,store=lib,seed=a.seed,bank_k=a.bank_k)
    lib = bank.Bank(os.environ["NAV8"],p1,os.environ["HIGH"],ids) if a.mixed else None
    train = Rows(frames,ids,g,p,y,lib,a.seed,16)
    return stage,train,valid,sha


class StepBatches:
    """Exactly global_batch scenes per step. Same stream on one device and torchrun."""
    def __init__(self,size,steps,global_batch,seed,rank,world,start=0):
        check(size>=global_batch and global_batch%world==0 and 0<=rank<world,"global batch")
        self.size,self.steps,self.b,self.seed = size,steps,global_batch,seed
        self.rank,self.world,self.start = rank,world,start

    def __iter__(self):
        cycle = self.size//self.b
        n = self.b//self.world
        for e in range(self.start//cycle,(self.steps+cycle-1)//cycle):
            idx = np.random.default_rng([self.seed,e]).permutation(self.size)
            for j in range(cycle):
                if self.start<=e*cycle+j<self.steps:
                    p = j*self.b + self.rank*n
                    yield [(int(i),e) for i in idx[p:p+n]]

    def __len__(self):
        return self.steps-self.start


def exposure(data,steps,batch,seed):
    """Replay just the deterministic IDs for the global stream, including dropped tails."""
    used = np.zeros(len(data),dtype=bool)
    keys = np.zeros((len(data),3,8),dtype=bool) if data.p is not None else None
    rows = np.zeros(bank.N_PLANS,dtype=bool) if data.store is not None else None
    for group in StepBatches(len(data),steps,batch,seed,0,1):
        for i,epoch in group:
            used[i] = True
            row = data.ids[i]
            if keys is not None:
                key,z = slots(row,epoch,data.seed)
                keys[i,key,z] = True
            if rows is not None:
                rows[data.store.indices(row,data.bank_k,data.seed+epoch)] = True
    return dict(steps=steps,frames=steps*batch,unique_frames=int(used.sum()),
                logs=len(np.unique(data.logs[used])),
                d0_q_exposures=steps*batch*16 if keys is not None else 0,
                unique_d0_slots=int(keys.sum()) if keys is not None else 0,
                bank_q_exposures=steps*batch*data.bank_k if rows is not None else 0,
                unique_bank_rows=int(rows.sum()) if rows is not None else 0)
