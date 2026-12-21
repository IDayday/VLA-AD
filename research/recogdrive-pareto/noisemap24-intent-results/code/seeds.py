"""Evaluate each fixed scorer, then average within scenes before resampling logs."""
import sys,json
from pathlib import Path
import numpy as np
root,p1,output,repo,prior,old=map(Path,sys.argv[1:])
sys.path.insert(0,str(repo/'research/recogdrive-pareto/noisemap21-direct-value'))
from assess import cache,base
g,split=base.design(p1)
rows=np.load(old/'Dense4096/live16/scores.npz',allow_pickle=False)['row']
assert len(set(rows))==256 and (split[rows]==1).all() and len(set(g[rows]))==13
ci=cache.ci_fn(g[rows])
with np.load(old/'Dense4096/live16/scores.npz',allow_pickle=False) as parent:
    req0,slot0=parent['z'],parent['chosen']
    s0=parent['y'][...,0]
    w0=cache.metrics(parent['y'],req0)['W90'].astype(bool)
def read(folder):
    with np.load(folder/'live16/scores.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['row'],rows)
        np.testing.assert_array_equal(f['keys'],[91,137])
        z,y=f['z'],f['y']
        d=cache.metrics(y,z)
        d.update(comfort=y[...,5],direction=y[...,6],match=(z==y[...,8]).astype(float),
                 below60=(y[...,0]<.6).astype(float))
        s=y[...,0]
        w=d['W90'].astype(bool)
        d.update(cross_class=(z!=req0).astype(float),
                 swap_inside=((z==req0)&(f['chosen']!=slot0)).astype(float),
                 gained=np.maximum(0,s-s0),given_back=np.maximum(0,s0-s),
                 kept90=((s0>=.9)&(s>=.9)).astype(float),
                 lost90=((s0>=.9)&(s<.9)).astype(float),new90=((s0<.9)&(s>=.9)).astype(float),
                 lostW90=(w0&~w).astype(float),newW90=(w&~w0).astype(float))
        for j in range(8):
            d['pick'+str(j)]=(z==j).astype(float)
            d['exec'+str(j)]=(y[...,8]==j).astype(float)
        return d
def mean_dicts(ds):
    return {k:np.mean([d[k] for d in ds],axis=0,dtype=np.float64) for k in ds[0]}
data={'Dense4096':read(old/'Dense4096')}
for ref in ('D0','A'):
    with np.load(prior/'view/direct'/ref/'scores.npz',allow_pickle=False) as f:
        order=base.at(f['row'],rows)
        idx=f['names'].tolist().index(ref)
        d=cache.metrics(f['y'][order,idx],f['z'][order,idx,None])
        data[ref]=d if ref=='D0' else {k:v for k,v in d.items() if k not in ('W','W90','WS')}
arms=['flat','pair','intent']
pairs=[('pair','flat'),('intent','pair'),('intent','flat')]+[(a,b) for a in arms for b in ('Dense4096','D0','A')]
def compare(vals):
    return {a+'_minus_'+b:cache.deltas(ci,vals[a],vals[b]) for a,b in pairs}
by_seed={}
all_data=[]
for seed in (19,37,71):
    prefix='D' if seed==19 else 'D'+str(seed)
    vals=data.copy()
    for arm in arms:
        tag=prefix+'_'+arm
        path=root/tag
        cfg=json.loads((path/'run.json').read_text())
        assert cfg['seed']==seed and cfg['steps']==2048 and cfg['parent']=='Dense4096'
        vals[arm]=read(path)
        live=json.loads((path/'actual-16.json').read_text())
        for name in (tag,*data):
            np.testing.assert_allclose(ci(vals[arm if name==tag else name])['S'],live['levels'][name]['S'],atol=1e-5,rtol=0)
    by_seed[seed]=compare(vals)
    all_data.append(vals)
means={**data,**{a:mean_dicts([v[a] for v in all_data]) for a in arms}}
delta=compare(means)
for k,v in delta.items():
    for m,x in v.items():
        np.testing.assert_allclose(x[0],np.mean([s[k][m][0] for s in by_seed.values()]),atol=1e-5,rtol=0)
output.write_text(json.dumps(dict(levels={k:ci(v) for k,v in means.items()},paired_mean=delta,
                                  by_seed=by_seed),allow_nan=False,indent=1)+'\n')
