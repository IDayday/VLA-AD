"""Run after restore.py and assess.py. Public outputs contain aggregates only."""
from pathlib import Path
from itertools import combinations
import hashlib,json,sys
import numpy as np
from assess import base,cache,ARMS
from live import join,fingerprint

view,p1,out,dest=map(Path,sys.argv[1:5])
levels={}
audit={}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for ref in ('D0','IL','A'):
    folder=view/'direct'/ref
    with np.load(folder/'scores.npz',allow_pickle=False) as f:
        if ref=='D0':
            rows=f['row']
            old=dict(f)
            plans=np.load(folder/'plans.npy',allow_pickle=False)
        ii=base.at(f['row'],rows)
        for i,arm in enumerate(f['names'].tolist()):
            if arm not in ('IL','A','V3','D0','FullR'):
                continue
            d=cache.metrics(f['y'][ii,i],f['z'][ii,i,None])
            if ref!='D0':
                d={k:v for k,v in d.items() if k not in ('W','W90','WS')}
            levels[arm]=d
group,split=base.design(p1)
ci=cache.ci_fn(group[rows])
assert len(set(group[rows]))==13 and np.all(split[rows]==1)

def match(label,a,b,i,j):
    ok=len(i)
    assert ok>0
    np.testing.assert_array_equal(a['y'][i],b['y'][j])
    np.testing.assert_array_equal(a['plans'][i],b['plans'][j])
    checks[label]={'matched_pairs':ok,'max_abs_pose':0,'max_abs_score':0}

for count in map(int,sys.argv[5:]):
    current={}
    checks={}
    main=json.loads((out/f'direct-{count}.json').read_text())
    for arm in ARMS:
        path=out/'live'/f'{arm}-{count}'
        with np.load(path/'scores.npz',allow_pickle=False) as f:
            d=dict(f)
        meta,raw=join(path,rows)
        assert meta['digest']==fingerprint(out/'models/top1',arm,count)
        assert meta['arm']==arm and meta['k']==count
        np.testing.assert_array_equal(d['row'],rows)
        for key in ('elapsed','chosen','z','native'):
            np.testing.assert_array_equal(d[key],raw[key])
        d['plans']=raw['plans']
        current[arm]=d
        label=f'{arm}-{count}'
        levels[label]=cache.metrics(d['y'],d['z'])
        for key,value in ci(levels[label]).items():
            np.testing.assert_allclose(value,main['levels'][arm][key],atol=1e-7,rtol=0)
        info=json.loads((path/'report.json').read_text())
        assert info['digest']==meta['digest'] and info['generated']==512*count
        info.pop('levels')
        info.update(scored=512,score_sha256=sha(path/'scores.npz'),
                    plan_sha256=hashlib.sha256(raw['plans'].tobytes()).hexdigest(),
                    total_generation_seconds=float(d['elapsed'].sum()))
        if count==1:
            i,j=np.where(old['z']==d['z'][:,0,None])
            # Multiple legacy arms can request the same class. Deduplicate by frame.
            i,ix=np.unique(i,return_index=True)
            j=j[ix]
            np.testing.assert_array_equal(d['plans'][i],plans[i,j])
            np.testing.assert_array_equal(d['y'][i],old['y'][i,j])
            info.update(legacy_same_request_frames=len(i),legacy_same_request_pairs=2*len(i),
                        legacy_max_abs_pose=0,legacy_max_abs_score=0)
        audit[label]=info
    for a,b in combinations(ARMS,2):
        x,y=current[a],current[b]
        i=np.where((x['chosen']==y['chosen']) & (x['z']==y['z']))
        match(a+'_'+b,x,y,i,i)
    audit[f'shared_{count}']=checks

table={name:ci(d) for name,d in levels.items()}
pairs={}
protected={}
for a,d in levels.items():
    if '-' not in a:
        continue
    pairs[a]={b:cache.deltas(ci,d,alt) for b,alt in levels.items() if b!=a}
    protected[a]={}
    for ref in ('D0','V3','FullR'):
        bounds={k:pairs[a][ref][k][1] for k in ['F','W','WS']}
        protected[a][ref]=dict(lower=bounds,passed=bool(bounds['F']>=-1 and bounds['W']>=-1 and bounds['WS']>=-.5))
    print(a,round(table[a]['S'][0],3),*[str(np.round(pairs[a][b]['S'],2)) for b in ('D0','V3','FullR','IL','A')],*[int(d['passed']) for d in protected[a].values()])
for name,obj in [('integrity',audit),('paired',dict(levels=table,deltas=pairs,protected=protected))]:
    (dest/(name+'.json')).write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
