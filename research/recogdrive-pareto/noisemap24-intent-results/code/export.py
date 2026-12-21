"""Publish only the explicit aggregate files after the job has completed."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
root,dest=map(Path,sys.argv[1:3])
def digest(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()
def read(f):
    return json.loads(f.read_text())
def save(f,d):
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
def copy(key):
    doc=read(root/key)
    save(dest/key,doc)

old=Path(sys.argv[3])
tags=sys.argv[4:]
for key in ('routing','plan','verified-8','verified-16384'):
    copy(key+'.json')
info=dict(base='026590ee84010ba97c107ae7fb910fb7873f04f0',fits={})
with np.load(old/'recovery/rebuilt/labels.npz',allow_pickle=False) as z:
    assert z['y'].shape==(256,2,16,9)
    info['pool_sha256']=z['pool'].item()
    info['labels_sha256']=hashlib.sha256(z['y'].tobytes()).hexdigest()
    full_rows=z['row']
    full_scores=z['y']
pool=[]
for rank in range(16):
    with np.load(old/'recovery/rebuilt'/f'part-{rank}.npz',allow_pickle=False) as part:
        np.testing.assert_array_equal(part['row'],full_rows[rank::16])
        pool.append(part['p'])
pool=np.stack(pool,axis=1).reshape(256,2,16,8,3)
assert hashlib.sha256(pool.tobytes()).hexdigest()==info['pool_sha256']
for t in tags:
    folder=root/t
    run=read(folder/'run.json')
    fit=read(folder/'fit.json')
    parent=run['parent']
    assert fit['complete'] and fit['meta']==run and fit['history'][-1]['step']==run['steps']==2048
    assert run['teacher']==digest(old/parent/'pool.pt')
    rec=dict(parent=parent,teacher=run['teacher'],timing=read(folder/'timing-0.json'),
             weights={k:digest(folder/(k+'.pt')) for k in ['best','last']})
    diag=read(folder/'pool.json')
    doc=read(folder/'actual-16.json')
    assert diag['locked'][t]==rec['weights']['best']
    for tag,h in diag['locked'].items():
        assert h==digest(root/tag/'best.pt')
    assert set(doc['live_minus_batched'])=={'S','W90','W','F'} and not any(doc['live_minus_batched'].values())
    directory=folder/'live16'
    file=directory/'scores.npz'
    with np.load(file,allow_pickle=False) as z:
        assert z['k']==16 and z['arm']==t and z['y'].shape==(256,2,9)
        assert z['digest'].item()==rec['weights']['best']
        np.testing.assert_array_equal(z['keys'],[91,137])
        np.testing.assert_allclose(np.quantile(z['elapsed'],[.5,.95]),doc['seconds_p50_p95'])
        world=int(z['world'])
        np.testing.assert_array_equal(z['row'],full_rows)
        ii,jj=np.indices((256,2))
        chosen=z['chosen']
        np.testing.assert_array_equal(full_scores[ii,jj,chosen],z['y'])
        np.testing.assert_array_equal(chosen//2,z['z'])
        selected=pool[ii,jj,chosen]
        for rank in range(world):
            with np.load(directory/f'part-{rank}.npz',allow_pickle=False) as live:
                np.testing.assert_array_equal(live['row'],full_rows[rank::world])
                np.testing.assert_array_equal(live['plans'],selected[rank::world])
        rec['live']=dict(matched_frozen_poses_and_labels=512,sum_seconds=float(z['elapsed'].sum()),
                         shards=world,scores_sha256=digest(file))
    for key in ('run','fit','pool','actual-16'):
        copy(t+'/'+key+'.json')
    info['fits'][t]=rec
save(dest/'runs.json',info)
