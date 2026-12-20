"""Frozen generation for independent discovery and for the negative-control readout."""
import sys,os,json,time
from pathlib import Path
import numpy as np
from export_bridge import checkpoint,cohort,file_sha
ROOT=Path(os.environ['NEW'])
KEYS=list(range(715200,715248))
def load(tag):
    import torch
    from intent_model import create
    path,sha=checkpoint(tag,200)
    agent=create('D0' if tag=='High' else tag,'stage2')
    ck=torch.load(path,map_location='cpu',weights_only=False)
    agent.load_state_dict({k.removeprefix('agent.'):v for k,v in ck['state_dict'].items()},strict=True)
    return agent.cuda().eval(),sha

def table(tag,rank,world):
    import torch,curve,extract
    extract.device()
    if tag=='teacher_neg':
        from types import SimpleNamespace
        from unittest.mock import patch
        with patch.object(extract,'checkpoint',side_effect=lambda m,e:load('neg')):
            extract.generate(SimpleNamespace(out=ROOT/'neg',model='neg',epoch=200,rank=rank,world=world,test=False))
        return
    folder=ROOT/'pool'/tag
    folder.mkdir(exist_ok=True,parents=True)
    dst=folder/f'{rank}.npz'
    rows=cohort()[rank::world]
    code=file_sha(Path(__file__))
    if dst.exists():
        with np.load(dst) as d:
            assert d['code']==code and np.array_equal(d['row'],rows)
        return
    model,sha=load(tag)
    tokens=np.load(Path(os.environ['NAV8'])/'tokens.npy')
    plans=[]; priors=[]
    with torch.inference_mode():
        for j,i in enumerate(rows):
            t=str(tokens[i])
            p,pi=curve.run(model,curve.read(i,t),t,KEYS,0,j==0)
            assert p.shape==(len(KEYS)*8+1,8,3)
            plans.append(p[:-1]);priors.append(pi)
            if j%8==0:print(tag,rank,j,time.time(),flush=True)
    extract.write(dst,row=rows,keys=KEYS,pi=priors,p=plans,sha=sha,code=code)

def score(tag,n):
    import label,multiprocessing as mp
    folder=ROOT/'pool'/tag
    files=sorted(folder.glob('[0-9]*.npz'))
    parts=[dict(np.load(f)) for f in files]
    assert len({str(p['sha']) for p in parts})==1 and all(np.array_equal(p['keys'],KEYS) for p in parts)
    assert all(p['code']==file_sha(Path(__file__)) for p in parts)
    ids=cohort()
    def join(k):return np.concatenate([p[k] for p in parts])
    assert np.array_equal(np.sort(ids),np.sort(join('row')))
    order=np.argsort(join('row'))[np.argsort(np.argsort(ids))]
    assert np.array_equal(join('row')[order],ids)
    with mp.get_context('fork').Pool(n,initializer=label.replay.init) as pool:
        y=np.stack(list(pool.imap(label.execute,zip(ids,join('p')[order])))).reshape(len(ids),len(KEYS),8,9)
    assert np.isfinite(y).all()
    dst=folder/'scored.npz'
    with dst.with_suffix('.tmp').open('wb') as f:
        np.savez(f,row=ids,pi=join('pi')[order],y=y,keys=KEYS,sha=parts[0]['sha'])
    dst.with_suffix('.tmp').replace(dst)
    print(tag,y.shape)
if __name__=='__main__':
    if sys.argv[1]=='score':score(sys.argv[2],int(sys.argv[3]))
    else:table(sys.argv[1],*map(int,sys.argv[2:]))
