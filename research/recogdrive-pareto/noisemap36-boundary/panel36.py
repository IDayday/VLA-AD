"""One shared training panel, deterministic log split. All row IDs private."""
from pathlib import Path
import os
import numpy as np
from couple36 import SEED

CHECKPOINTS = {"D0": ("D0",0), "A10": ("A",10), "A20": ("A",20)}
PARTS = ("cal","rep")
SHARDS = 2


def root():
    return Path(os.environ["OUT36"])


def private_row(model,row):
    return root()/"private"/model/f"{row}.npz"


def read():
    with np.load(root()/"private/panel.npz",allow_pickle=False) as p:
        return {k:p[k] for k in p.files}


def task_rows(panel,part,shard):
    return tuple(panel[part+"_"+k][shard::SHARDS] for k in ("rows","log"))


def build(split,groups,held,count=256):
    # Exclude whole source logs of dev and extra even if another frame is marked train.
    group=np.unique(groups,return_inverse=True)[1].reshape(-1)
    train=np.flatnonzero((np.asarray(split).reshape(-1)==0) & ~np.isin(group,group[held]))
    rng=np.random.default_rng(SEED)
    logs=rng.permutation(np.unique(group[train]))
    # Opaque integer labels for matched cluster counts; no public row list.
    ids=np.zeros(len(group),dtype=int)
    data={}
    for j,part in enumerate(PARTS):
        subset=logs[j::2]
        buckets=[]
        for i,log in enumerate(subset):
            pool=train[group[train]==log]
            ids[pool]=i
            buckets.append(list(rng.permutation(pool)))
        picked=[]
        while len(picked)<count and any(buckets):
            for bucket in buckets:
                if bucket and len(picked)<count:
                    picked.append(bucket.pop())
        if len(picked)!=count:
            raise RuntimeError("not enough training rows after evaluation-log exclusion")
        data[part+"_rows"]=np.array(picked)
        data[part+"_log"]=ids[picked]
    return data


def main():
    from feed32 import design
    from engine34 import save_array, put
    from panels import scores
    path=root()/"private/panel.npz"
    if not path.exists():
        held=np.concatenate([scores(name,"D0",0)["row"] for name in ("dev","extra")]).astype(int)
        save_array(path,**build(design("split"),design("group"),held))
    data=read()
    put(root()/"public/panel.json",dict(seed=SEED,shards=SHARDS,
        per_split={k:dict(rows=len(data[k+"_rows"]),logs=len(np.unique(data[k+"_log"]))) for k in PARTS}))


if __name__ == "__main__":
    main()
