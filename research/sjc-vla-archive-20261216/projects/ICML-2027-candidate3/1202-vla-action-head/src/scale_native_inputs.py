"""Use the original frozen policy and native routines on the registered additional TRAIN rows."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import read,sha
from scale_native_panel import BASE,PANEL


def extract(a):
    import policy_credit_features as f
    f.BASE=BASE;f.PANEL=PANEL;a.split='TRAIN';a.out=BASE/('fixture' if a.fixture else 'TRAIN')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:return f.rank_work(a)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world:raise ValueError('Wrong number of physical ranks')
    children=[]
    for r,d in enumerate(devices):
        log=(a.out/f'worker-{r:02d}.log').open('a')
        children.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                      env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for p,log in children:codes.append(p.wait());log.close()
    if any(codes):raise RuntimeError(f'Failed extra menus {codes}')
    collected={}
    for r in range(a.world):
        directory=a.out/f'rank-{r:02d}';rec=read(directory/'PASS.json')
        if rec['identity']['panel']!=sha(PANEL) or rec['menu_sha256']!=sha(directory/'menu.npz'):raise ValueError('Expanded menus unsealed')
        with np.load(directory/'menu.npz') as z:
            for k in z.files:collected.setdefault(k,[]).append(z[k])
    merged={k:np.concatenate(v) for k,v in collected.items()};ix=merged['indices']
    if not np.array_equal(ix,np.arange(len(ix))) or list(merged['token'])!=[r['token'] for r in read(PANEL)['rows'][:len(ix)]]:
        raise ValueError('Incomplete or unordered additional menus')
    if not a.fixture:
        if len(ix)!=read(PANEL)['append_rows']:raise ValueError('Incomplete source population')
        with np.load(BASE/'fixture/menu.npz') as z:
            for k in ('ids','chosen','base'):np.testing.assert_array_equal(z[k],merged[k][z['indices']])
    np.savez(a.out/'menu.npz',**merged)
    atomic_json(a.out/'PASS.json',{'status':'PASS','panel':'TRAIN-additions','observations':len(ix),'world':a.world,
         'split_spec':sha(PANEL),'menu_sha256':sha(a.out/'menu.npz'),'contains_outcomes':False,
         'wrapper_sha':sha(Path(__file__)),'frozen_action_head_code':sha(Path(f.__file__))})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('features','native','join'))
    p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int);p.add_argument('--fixture',action='store_true')
    p.add_argument('--workers',type=int,default=45);p.add_argument('--version',choices=('v1.1','v2.2'))
    a=p.parse_args()
    if a.phase=='features':extract(a)
    elif a.phase=='native':
        import policy_credit_native as n
        n.BASE=BASE;n.PANEL=PANEL;n.main(a)
    else:
        import policy_credit_learning_data as j
        j.BASE=BASE;j.PANEL=PANEL;j.main(a)
