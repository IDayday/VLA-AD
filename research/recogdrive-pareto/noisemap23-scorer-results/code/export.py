"""Publish only the explicit aggregate files after the job has completed."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
root,dest=map(Path,sys.argv[1:3])
tags=sys.argv[3:]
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

for key in ('recovery/previous','recovery/reconstructed','bank','plan','slow/dose','fail/dose','extra-verify-8','extra-verify-26222'):
    if key=='extra-verify-26222' and not (root/(key+'.json')).exists():continue
    copy(key+'.json')
info=dict(base='325dc028e195d368580fddecda8e3184b7382cee',fits={})
with np.load(root/'recovery/rebuilt/labels.npz',allow_pickle=False) as z:
    assert z['y'].shape==(256,2,16,9)
    info['pool_sha256']=z['pool'].item()
    info['labels_sha256']=hashlib.sha256(z['y'].tobytes()).hexdigest()
    full_rows=z['row']
    full_scores=z['y']
pool=[]
for rank in range(16):
    with np.load(root/'recovery/rebuilt'/f'part-{rank}.npz',allow_pickle=False) as part:
        np.testing.assert_array_equal(part['row'],full_rows[rank::16])
        pool.append(part['p'])
pool=np.stack(pool,axis=1).reshape(256,2,16,8,3)
assert hashlib.sha256(pool.tobytes()).hexdigest()==info['pool_sha256']
for t in tags:
    path=root/t
    run=read(path/'run.json')
    fit=read(path/'fit.json')
    assert fit['complete'] and run==fit['config'] and run['world']==1
    assert fit['history'][-1]['step']==run['steps']+run['pre_steps']
    for key in ('run','dose','fit'):
        copy(t+'/'+key+'.json')
    rec=dict(timing=read(path/'timing-0.json'),weights={k:digest(path/(k+'.pt')) for k in ['one','pool']},live={})
    for key in ('cache','pool','actual-1','actual-16'):
        if (path/(key+'.json')).exists():
            copy(t+'/'+key+'.json')
    for k in [1,16]:
        directory=path/('live'+str(k))
        if not directory.exists(): continue
        doc=read(path/f'actual-{k}.json')
        file=directory/'scores.npz'
        with np.load(file,allow_pickle=False) as z:
            assert z['k']==k and z['arm']==t and z['y'].shape==(256,2,9)
            assert z['digest'].item()==rec['weights']['one' if k==1 else 'pool']
            np.testing.assert_array_equal(z['keys'],[91,137])
            np.testing.assert_allclose(np.quantile(z['elapsed'],[.5,.95]),doc['seconds_p50_p95'])
            rec['live'][str(k)]=dict(sum_seconds=float(z['elapsed'].sum()),shards=int(z['world']),scores_sha256=digest(file))
            if k==16:
                np.testing.assert_array_equal(z['row'],full_rows)
                ii,jj=np.indices((256,2))
                chosen=z['chosen']
                np.testing.assert_array_equal(full_scores[ii,jj,chosen],z['y'])
                np.testing.assert_array_equal(chosen//2,z['z'])
                selected=pool[ii,jj,chosen]
                for rank in range(int(z['world'])):
                    with np.load(directory/f'part-{rank}.npz',allow_pickle=False) as live:
                        np.testing.assert_array_equal(live['row'],full_rows[rank::int(z['world'])])
                        np.testing.assert_array_equal(live['plans'],selected[rank::int(z['world'])])
                rec['live']['16']['matched_frozen_poses_and_labels']=512
    info['fits'][t]=rec
save(dest/'runs.json',info)
