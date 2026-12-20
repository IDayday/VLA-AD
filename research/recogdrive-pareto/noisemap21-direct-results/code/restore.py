"""Build a private read-only-input compatibility view from verified original shards."""
from pathlib import Path
import numpy as np
import sys
from optimize import base
root,dest=map(Path,sys.argv[1:])
for name in ('D0','IL','A'):
    folder=root/'direct'/name
    with np.load(folder/'scores.npz',allow_pickle=False) as f:
        s=dict(f)
    parts=[]
    for path in sorted(folder.glob('[0-9]*.npz')):
        with np.load(path,allow_pickle=False) as p:
            for key in ['names','sha']:
                np.testing.assert_array_equal(p[key],s[key])
            np.testing.assert_array_equal(p['keys'],[91,137])
            parts.append((p['row'],p['z'],p['p'],p['keys']))
    rows,z,poses=(np.concatenate(seq) for seq in list(zip(*parts))[:3])
    ix=base.at(rows,s['row'])
    assert len(rows)==len(ix)==256
    np.testing.assert_array_equal(z[ix],s['z'])
    assert poses.shape==(*z.shape,2,8,3)
    if 'keys' in s:
        np.testing.assert_array_equal(s['keys'],parts[0][3])
    s['keys']=parts[0][3]
    target=dest/'direct'/name
    target.mkdir(parents=True,exist_ok=True)
    with (target/'scores.npz').open('xb') as file:
        np.savez(file,**s)
    np.save(target/'plans.npy',poses[ix])
    print(name,len(parts),len(rows),s['keys'])
