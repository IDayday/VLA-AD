"""Check training and all deployment readouts on the same real DSW/DLC fixture."""
from pathlib import Path
import argparse
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read


def check(a):
    if read(a.target/'PASS.json')['status']!='PASS':raise ValueError('Target training receipt absent')
    key='cut-s1202'
    with np.load(a.dsw/key/'reference-84.npz') as d,np.load(a.target/key/'reference-84.npz') as t:
        if d.files!=t.files:raise ValueError('Different response layout')
        error={k:float(np.max(np.abs(d[k]-t[k]))) for k in t.files}
        if any(v>2e-4 for v in error.values()):raise ValueError(f'Fixture forecast parity {error}')
        for f in ('absolute','joint','free','cut','bern','flow','plain_flow'):
            if np.any(t[f][:,84]!=0):raise ValueError('Specified reference incurred harm relative to itself')
    atomic_json(a.target/'DSW-PARITY.json',{'status':'PASS','world':16,'recipes':4,'seeds':4,'max_errors':error,
            'parity_recipe':key,'true_train_samples':2})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dsw',type=Path,required=True);p.add_argument('--target',type=Path,required=True)
    check(p.parse_args())
