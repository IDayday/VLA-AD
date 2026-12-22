"""Global scene stream for long D0 runs. Supply the *original* row to records.Frames.
Only the index and draw-key stream resume here. Checkpoint the actor, optimizer,
scheduler, reference identity, allocation statistics and all trainer RNGs separately.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def integer(n, low=1):
    check(isinstance(n,(int,np.integer)) and not isinstance(n,bool) and n>=low,"invalid integer")
    return int(n)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def from_split(split, logs, cohort):
    check(split.ndim==1 and split.shape==logs.shape and np.isin(split,[0,1]).all(),
          "split and group arrays")
    train = np.flatnonzero(split==0)
    check(len(train)>0 and (split==1).any() and not np.intersect1d(logs[train],logs[split==1]).size,
          "empty fold or overlapping logs")
    if cohort=="full":
        return train
    if cohort=="pilot":
        check(len(train)>2048,"pilot reserve")
        reserved = np.random.default_rng(1729).permutation(train)[:2048]
        return np.setdiff1d(train,reserved)
    check(cohort=="fit" and len(train)>=8192,"fit cohort requires 8192 training rows")
    orig = np.sort(np.random.default_rng(416019).choice(train,8192,replace=False))
    labels = np.unique(logs[orig])
    held = np.random.default_rng(416020).permutation(labels)[:round(.2*len(labels))]
    return train[~np.isin(logs[train],held)]


class Schedule:
    """Every scene once per epoch, then a rotating subset for the last global batch.
    Repeats always receive fresh draws. The group size counts *new scored outputs*
    including pilot or reference outputs if scored, excluding unscored BC draws.
    """
    def __init__(self, rows, *, epochs=20, batch=64, group=16, seed=901931, cohort="custom"):
        self.epochs,self.batch,self.group = map(integer,(epochs,batch,group))
        self.seed = integer(seed,0)
        r = np.asarray(rows)
        check(r.ndim==1 and r.dtype.kind in "iu" and len(r)>=self.batch and r.min()>=0
              and r.max()<=np.iinfo(np.int64).max and len(np.unique(r))==len(r),"invalid rows")
        self.rows = np.sort(r.astype(np.int64))
        self.rows.flags.writeable = False
        self.cohort = cohort
        self.per_epoch = (len(r)+self.batch-1)//self.batch
        self.extra = self.per_epoch*self.batch-len(r)
        self.steps = self.per_epoch*self.epochs
        self.feedback = self.steps*self.batch*self.group
        self.rotation = np.random.default_rng([self.seed,28]).permutation(self.rows)
        self.rotation.flags.writeable = False
        self.base = int(np.random.default_rng([self.seed,29]).integers(0,2**62,dtype=np.int64))
        check(self.steps*self.batch < 2**62,"draw-key range")
        self.signature = dict(version=1,cohort=cohort,epochs=self.epochs,batch=self.batch,
                              group=self.group,seed=self.seed,rows=digest(self.rows),
                              rotation=digest(self.rotation),base=self.base,numpy=np.__version__)

    @classmethod
    def from_p1(cls,p1,cohort="full",**settings):
        src = Path(p1)/"design"
        split,logs = (np.load(src/(k+".npy"),allow_pickle=False) for k in ("split","group"))
        proof = Path(__file__).resolve().parent.parent/"noisemap20-stage2/attribution/g19/table.json"
        record = json.loads(proof.read_bytes())
        check(split.shape==logs.shape==(103288,) and record["rows"]==85109
              and (split==0).sum()==85109 and digest(split)==record["sources"]["split"]
              and digest(logs)==record["sources"]["log_groups"],"P1 split or group differs")
        return cls(from_split(split,logs,cohort),cohort=cohort,**settings)

    def epoch_rows(self,epoch):
        epoch = integer(epoch,0)
        check(epoch<self.epochs,"epoch out of range")
        rng = np.random.default_rng(self.seed if not epoch else [self.seed,epoch,30])
        order = rng.permutation(self.rows)
        if self.extra:
            bonus = self.rotation[(epoch*self.extra+np.arange(self.extra))%len(order)]
            # Keep repeated IDs away from the partial final batch before padding.
            in_bonus = np.isin(order,bonus)
            tail = len(order)-(self.batch-self.extra)
            later = np.flatnonzero(in_bonus[tail:])+tail
            earlier = np.flatnonzero(~in_bonus[:tail])[:len(later)]
            order[later],order[earlier] = order[earlier],order[later]
            order = np.concatenate((order,bonus))
        return order.reshape(self.per_epoch,self.batch)

    def batches(self,rank=0,world=1,start=0):
        rank,world,start = integer(rank,0),integer(world),integer(start,0)
        check(rank<world and self.batch%world==0 and start<=self.steps,"rank/world/resume")
        n = self.batch//world
        for epoch in range(start//self.per_epoch,self.epochs):
            base = epoch*self.per_epoch
            for j,row in enumerate(self.epoch_rows(epoch)):
                step = base+j
                if step>=start:
                    k = self.base+step*self.batch+rank*n
                    yield step,row[rank*n:(rank+1)*n].copy(),np.arange(k,k+n,dtype=np.int64)

    def state(self,done):
        done = integer(done,0)
        check(done<=self.steps,"resume past end")
        return dict(schedule=self.signature.copy(),done=done,
                    scored=done*self.batch*self.group)

    def resume(self,state):
        check(isinstance(state,dict) and "done" in state and state==self.state(state["done"]),
              "schedule or feedback mismatch")
        return int(state["done"])

    def report(self):
        return dict(**self.signature,unique_scenes=len(self.rows),steps_per_epoch=self.per_epoch,
                    repeats_per_epoch=self.extra,steps=self.steps,
                    total_exposures=self.batch*self.steps,training_scores=self.feedback,
                    scores_per_epoch=self.feedback//self.epochs,
                    note="Counts all scheduled slots including padding. Log evaluation, extra labels, "
                         "retries and unscored draws separately. Full includes 23 inner logs.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1",type=Path,required=True)
    parser.add_argument("--cohort",choices=["full","fit","pilot"],default="full")
    for key,default in (("seed",901931),("epochs",20),("batch",64),("group",16)):
        parser.add_argument("--"+key,type=int,default=default)
    print(json.dumps(Schedule.from_p1(**vars(parser.parse_args())).report(),indent=2))
