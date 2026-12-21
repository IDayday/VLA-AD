"""Verify cached frame order, source image identity and grid variation on fixed rows."""
import os,json,hashlib,sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,os.environ['J'])
import pack26
t=sys.argv[1]
dest=Path(os.environ['OUT'])/t
v=dest/'vision'
m=dest/'manifest.npz'
if t=='dev':
    dest=dest.parent
    m=dest/'dev.npz'
    v=dest/'dev-vision'
r,pose,slots,paths,root,digest=pack26.index(v,m)
assert np.array_equal(np.unique(slots),np.arange(len(paths)))
assert slots.shape==(len(r),6)
cam=np.array([Path(f).parts[-2] for f in paths])
assert (cam[slots]==['CAM_F0']*4+['CAM_L0','CAM_R0']).all()
delta=np.diff(pose[:,:4,-1],axis=1)
assert ((abs(delta-.5)<.05)|(abs(delta-1)<.05)).all()
cache=pack26.VisualCache(v,m)
sim=[];sizes=set();bounds=[];ratios=[];diff=[]
for i in np.linspace(0,len(r)-1,24,dtype=int):
    seen=set()
    for path in paths[slots[i]]:
        f=Path(root)/path
        seen.add(hashlib.sha256(f.read_bytes()).digest())
        with Image.open(f) as im:sizes.add(im.size)
    assert len(seen)==6
    a,_=cache[int(r[i])]; a=a.astype('f4')
    assert a.shape==(6,6,10,1024) and np.isfinite(a).all()
    bounds.extend([a.min(),a.max()])
    x=a[:4].reshape(4,-1)
    sim.extend(np.sum(x[1:]*x[:-1],axis=-1)/(np.linalg.norm(x[1:],axis=-1)*np.linalg.norm(x[:-1],axis=-1)))
    diff.extend(np.mean(abs(x[1:]-x[:-1]),axis=-1))
assert min(diff)>0
summary=dict(rows=len(r),images=len(paths),views=6,grid=[6,10,1024],width_height=sorted(sizes),checked=24,distinct_per_sample=6,
             irregular_rows=int((delta>.75).any(axis=1).sum()),dt_range=[float(delta.min()),float(delta.max())],
             cosine_range=[float(min(sim)),float(max(sim))],median_cosine=float(np.median(sim)),
             mean_abs_change=float(np.mean(diff)),bounds=[float(min(bounds)),float(max(bounds))],identity=cache.identity,
             tower=json.loads((v/'COMPLETE.json').read_text())['shards'][0]['model'])
print(summary)
(dest/('camera.json' if t!='dev' else 'dev-camera.json')).write_text(json.dumps(summary,indent=2)+'\n')
