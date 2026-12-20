"""Average paired scene differences over fixed scorer seeds before resampling logs."""
import sys,json
from pathlib import Path
import numpy as np
root,p1,output,repo,prior=map(Path,sys.argv[1:])
sys.path.insert(0,str(repo/'research/recogdrive-pareto/noisemap21-direct-value'))
from assess import cache,base
g,split=base.design(p1)
rows=np.load(root/'FullParts/live1/scores.npz',allow_pickle=False)['row']
assert len(set(rows))==256 and (split[rows]==1).all() and len(set(g[rows]))==13
ci=cache.ci_fn(g[rows])
def read(t,k):
    with np.load(root/t/f'live{k}/scores.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['row'],rows)
        np.testing.assert_array_equal(f['keys'],[91,137])
        d=cache.metrics(f['y'],f['z'])
        d.update(comfort=f['y'][...,5],direction=f['y'][...,6],match=(f['z']==f['y'][...,8]).astype(float))
        return d
doc={}
for k in (1,16):
    paired={}
    levels={}
    for seed in (19,37,71):
        suffix='' if seed==19 else str(seed)
        a,b=['Dense'+suffix,'FullParts'+suffix]
        for name in (a,b):
            cfg=json.loads((root/name/'run.json').read_bytes())
            assert cfg['seed']==seed and cfg['steps']==2048
        x,y=read(a,k),read(b,k)
        paired[seed]=cache.deltas(ci,x,y)
        for name,data in [('Dense',x),('FullParts',y)]:
            levels.setdefault(name,[]).append(data)
        saved=json.loads((root/a/f'actual-{k}.json').read_bytes())
        np.testing.assert_allclose(paired[seed]['S'],saved['differences'][b]['S'],rtol=0,atol=1e-5)
    means={n:{m:np.mean([d[m] for d in v],axis=0,dtype=np.float64) for m in v[0]} for n,v in levels.items()}
    delta=cache.deltas(ci,means['Dense'],means['FullParts'])
    for m,v in delta.items():
        np.testing.assert_allclose(v[0],np.mean([x[m][0] for x in paired.values()]),atol=1e-5,rtol=0)
    refs={}
    for ref in ('D0','A','IL'):
        with np.load(prior/'view/direct'/ref/'scores.npz',allow_pickle=False) as f:
            order=base.at(f['row'],rows)
            idx=f['names'].tolist().index(ref)
            d=cache.metrics(f['y'][order,idx],f['z'][order,idx,None])
            if ref!='D0':
                d={m:v for m,v in d.items() if m not in ('W','W90','WS')}
            refs[ref]=d
    for r in (['mse-1'] if k==1 else ['mse-1','direct-16']):
        with np.load(prior/'main/live'/r/'scores.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['row'],rows)
            refs[r]=cache.metrics(f['y'],f['z'])
    baselines={name:cache.deltas(ci,means['Dense'],r) for name,r in refs.items()}
    for name,r in refs.items():
        expected=json.loads((root/'Dense'/f'actual-{k}.json').read_bytes())['levels'][name]['S']
        np.testing.assert_allclose(ci(r)['S'],expected,rtol=0,atol=1e-5)
    doc[str(k)]=dict(dense_minus_baselines=baselines,by_seed=paired,levels={n:ci(v) for n,v in means.items()},paired_mean=delta)
output.write_text(json.dumps(doc,allow_nan=False,indent=1)+'\n')
