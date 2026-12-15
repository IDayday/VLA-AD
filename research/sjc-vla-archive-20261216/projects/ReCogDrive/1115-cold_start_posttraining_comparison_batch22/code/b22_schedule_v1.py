"""Deterministic nominal epochs, valid tail, mutually exclusive BAL pools."""
import math
import numpy as np

def batches(cfg,meta,epoch,hard=None):
    ids=np.asarray(meta['indices']['TRAIN'],np.int64);B=cfg['global_batch']
    rng=np.random.default_rng(cfg['seed']+100003*epoch)
    if cfg['sampling']=='NAT':
        order=rng.permutation(ids)
    else:
        assert hard is not None
        hard=np.asarray(hard,np.int64);other=np.setdiff1d(ids,hard,assume_unique=True)
        assert len(hard)>0 and len(other)>0 and len(other)+len(hard)==len(ids)
        # Alternating domains in a globally shuffled row permutation ensures
        # the final odd valid tail differs by at most one. No natural overlap.
        order=[]
        for j in range(math.ceil(len(ids)/B)):
            count=min(B,len(ids)-j*B);nh=count//2+(int(epoch%2==0) if count%2 else 0)
            values=np.concatenate([rng.choice(hard,nh,replace=True),rng.choice(other,count-nh,replace=True)])
            order.extend(rng.permutation(values))
        order=np.asarray(order,np.int64)
    result=[]
    for start in range(0,len(ids),B):
        valid=min(B,len(ids)-start);values=order[start:start+valid].tolist()
        result.append(dict(indices=values+[int(order[j%len(order)]) for j in range(B-valid)],valid_count=valid))
    return result

def lr_factor(cfg,update):
    prefix=cfg['schedule_updates'];warm=max(16,math.ceil(prefix*.05))
    if update<warm:return (update+1)/warm
    t=min(1.,(update+1-warm)/max(1,prefix-warm))
    # Pilot fixed 10% endpoint; formal prefix also reaches 10% at the declared
    # budget edge. Later extension/drop stages are explicit separate configs.
    return .1+.9*.5*(1+math.cos(math.pi*t))
