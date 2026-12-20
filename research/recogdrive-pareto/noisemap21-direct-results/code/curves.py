"""Deterministic audit. Log batch-weighted train objective via a transparent observer."""
import hashlib, multiprocessing as mp, json, sys
from pathlib import Path
import numpy as np
import optimize as o

def audit(config):
    kind,seed,arm=config
    steps=[]
    original=o.decision_step
    def record(x,*args):
        loss,grad=original(x,*args)
        steps.append((float(loss),len(x)))
        return loss,grad
    o.decision_step=record
    try:
        docs=o.fit(data[kind],tr,va,logs,arm,seed,24,kind)
    finally:
        o.decision_step=original
    name=f'{kind}-{arm}-{seed}'
    batch=np.array(steps).reshape(24,-1,2)
    assert (batch[:,:,1].sum(1)==len(tr)).all()
    d={'train_objective':((batch[:,:,0]*batch[:,:,1]).sum(1)/len(tr)).tolist(),
       'validation_S_MSE':docs['top1']['curve']}
    for rule,expected in docs.items():
        path=out/'models'/rule/(name+'.npz')
        with np.load(path,allow_pickle=False) as a:
            assert set(a.files)==set(expected)|{'sha'}
            for key,value in dict(**expected,sha=sha).items():
                np.testing.assert_array_equal(a[key],value,err_msg=name+' '+key)
        d[rule]=dict(epoch=int(expected['epoch']),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(name,flush=True)
    return name,d

if __name__=='__main__':
    root,p1,out,dst=map(Path,sys.argv[1:])
    x,p,y,tr,va,logs,sha=o.base.arrays(root,p1)
    data={k:o.prepare(x,p,y,k,tr) for k in o.KINDS}
    with mp.get_context('fork').Pool(5) as pool:
        results=dict(pool.map(audit,[(k,s,a) for k in o.KINDS for s in o.SEEDS for a in o.ARMS]))
    dst.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
