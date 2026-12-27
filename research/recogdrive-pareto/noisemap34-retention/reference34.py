"""Share one private train-only D0 bank for G1 and G2, independent of dev."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import engine34 as eng
from retention34 import anchors, GROUPS


def candidates():
    from feed32 import design
    idx = eng.d0rows()
    s = design("support")[idx].astype(bool)
    return idx[(s.sum(1)>=2)&s[:,1:4].any(1)]


def chunks(index,n):
    rows=candidates()[index::n]
    for start in range(0,len(rows),256):
        yield (eng.root()/f"private/reference/v1-{n}/p{index:03}/{start:07}.npz",
               rows[start:start+256])


def run(args):
    import train32 as tr
    import torch
    from feed32 import design
    from runtime32 import settings
    torch.set_num_threads(1)
    torch.manual_seed(340001)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a=eng.selected("D0",0)
    s=design("support")
    profile=settings()
    with eng.cpu_pool(args.workers) as pool, ThreadPoolExecutor(2) as io, \
         tr.execution_context(a.action_head,profile),patch.object(tr,"score",eng.score34):
        for path,rows in chunks(args.shard,args.shards):
            if path.exists():
                continue
            def replay(stream):
                values=[]
                for i in range(0,len(rows),args.batch):
                    sub=rows[i:i+args.batch]
                    parts=tr.collect(a,pool,io,sub,eng.tape(sub,stream),args.batch,
                                     False,eng.times())
                    values.extend(eng.batch_scores(p) for p in parts)
                return np.concatenate(values)
            screen,estimate=replay(1),replay(2)
            mask,ref=anchors(s[rows],screen,estimate)
            eng.save_array(path,rows=rows,mask=mask,ref=ref)
    # Status, no identities or per-row outcomes.
    eng.put(eng.root()/f"public/reference/v1-{args.shards}-p{args.shard:03}.json",
            dict(shard=args.shard,shards=args.shards,status="done"))


def merge(n):
    from feed32 import design
    size=len(design('split'))
    mask=np.zeros((size,3),bool)
    ref=np.zeros((size,3,2),np.float32)
    count=0
    for shard in range(n):
        for path,_ in chunks(shard,n):
            with np.load(path,allow_pickle=False) as z:
                idx=z["rows"]
                mask[idx]=z["mask"]
                ref[idx]=z["ref"]
                count+=len(idx)
    ng=mask.sum(0)
    nt=int((design("split")==0).sum())
    scale=np.divide(float(nt),ng,out=np.zeros(3),where=ng>0)
    eng.put(eng.root()/"public/reference/frozen.json",
            dict(groups=GROUPS,train_rows=nt,candidate_rows=count,active=ng.tolist(),
                 sums=(ref*mask[...,None]).sum(0).tolist(),logical_feedback=32*count,
                 seed=340001,shards=n,streams=[1,2]))
    if not ng.any():
        raise RuntimeError("no eligible training requests; record blocked_empty_support")
    eng.save_array(eng.root()/"private/reference/frozen.npz",mask=mask,ref=ref,scale=scale)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--merge",action="store_true")
    a=p.parse_args()
    if not 0<=a.shard<a.shards or min(a.batch,a.workers)<1:
        p.error("invalid shard or worker layout")
    if a.merge:merge(a.shards)
    else:run(a)

