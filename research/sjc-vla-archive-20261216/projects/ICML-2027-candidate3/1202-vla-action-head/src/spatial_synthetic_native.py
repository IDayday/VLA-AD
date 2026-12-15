"""Compute native single-command outcomes on the strong spatial head's own SimScale proposals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import lzma
import multiprocessing as mp
from pathlib import Path
import pickle
import numpy as np

import clean_bank_score as native
from clean_bank import score
from simscale_build import target_path
import simscale_metrics as sim
from spatial_synthetic_panel import BASE,PANEL
from residual_panel import read,sha
from tracking_geometry import load_vocabulary


def initialize():
    sim.init()
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    score.trajectory_sampling=TrajectorySampling(num_poses=40,interval_length=.1)
    native.poses=load_vocabulary().astype(np.float64)


def cache_for(r):
    original=target_path(r['uid'])
    if original.exists():cache=score.load_cache(original)
    else:
        path=BASE/'metric-caches'/r['uid'][:2]/(r['uid']+'.pkl.xz')
        if path.exists():cache=score.load_cache(path)
        else:
            _,cache=sim.scene_for(r);cache=replace(cache,file_path=path)
            path.parent.mkdir(parents=True,exist_ok=True)
            score.atomic(path,lzma.compress(pickle.dumps(cache,pickle.HIGHEST_PROTOCOL),preset=1))
    from navsim.common.enums import SceneFrameType
    if cache.scene_type!=SceneFrameType.SYNTHETIC or cache.human_trajectory is not None:
        raise ValueError('Published synthetic PDM input was treated as human')
    return cache


def measure(part):
    result=[];errors=[]
    for local in part:
        i=INDEX[local];r=ROWS[i];ids=MENUS[local]
        c=cache_for(r);targets=native.vectorized_labels(c,ids,'v2.2')
        j=(i*43+5)%64
        real=native.native_labels(c,ids[j],'v2.2','TRAIN',c.log_name,r['uid'])
        err=float(np.abs(targets[j]-real).max())
        if err>1e-8 or not np.isfinite(targets).all():raise ValueError('Native PDM single-action mismatch')
        result.append(targets.astype(np.float32));errors.append(err)
    return np.stack(result),max(errors)


def main(a):
    global ROWS,INDEX,MENUS
    ROWS=read(PANEL)['rows']
    feat=BASE/('fixture' if a.fixture else f'tier-{a.tier:02d}')
    out=BASE/('native-fixture' if a.fixture else f'native-{a.tier:02d}');out.mkdir(parents=True,exist_ok=True)
    s=read(feat/'PASS.json')
    if s['panel']!=sha(PANEL) or s['menus']!=sha(feat/'menus.npz'):raise ValueError('Renderer or shortlist identity changed')
    with np.load(feat/'menus.npz') as z:INDEX=z['index'];MENUS=z['ids']
    signature={'menus':s['menus'],'code':sha(Path(__file__)),'official':sha(Path(native.__file__)),
              'source_type':'synthetic','interval':.1,'panel':s['panel']}
    seal=out/'seal.json'
    if seal.exists() and read(seal)!=signature:raise ValueError('Conflicting synthetic feedback')
    if not seal.exists():score.dump(seal,signature)
    blocks=[np.arange(j,min(j+32,len(INDEX))) for j in range(0,len(INDEX),32)];todo=[]
    for j,part in enumerate(blocks):
        p=out/f'block-{j:04d}.npz'
        if p.with_suffix('.json').exists():
            r=read(p.with_suffix('.json'))
            if r['index']!=INDEX[part].tolist() or sha(p)!=r['sha256']:raise ValueError('Corrupt original block')
        else:todo.append((j,part))
    if todo:
        with ProcessPoolExecutor(max_workers=min(a.workers,len(todo)),initializer=initialize,mp_context=mp.get_context('fork')) as executor:
            for (j,part),(y,e) in zip(todo,executor.map(measure,[p for _,p in todo]),strict=True):
                p=out/f'block-{j:04d}.npz';tmp=p.with_suffix('.pending.npz')
                np.savez_compressed(tmp,metrics=y);tmp.replace(p)
                score.dump(p.with_suffix('.json'),{'index':INDEX[part].tolist(),'error':e,'sha256':sha(p)})
    all_y=[];errors=[]
    for j in range(len(blocks)):
        p=out/f'block-{j:04d}.npz';errors.append(read(p.with_suffix('.json'))['error'])
        with np.load(p) as z:all_y.append(z['metrics'])
    truth=np.concatenate(all_y);p=out/'feedback.npz';tmp=p.with_suffix('.pending.npz')
    if truth.shape!=(len(INDEX),64,9):raise ValueError('Incomplete synthetic feedback')
    np.savez_compressed(tmp,index=INDEX,uid=[ROWS[i]['uid'] for i in INDEX],ids=MENUS,metrics=truth,fields=native.V2_FIELDS);tmp.replace(p)
    score.dump(out/'PASS.json',{'status':'PASS','rows':len(INDEX),'proposals':64,'native_singletons':len(INDEX),
                   'maximum_error':max(errors),'output':sha(p),'renderer_inputs':s['panel'],'v1_supervision':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--tier',type=int,choices=range(5),default=0)
    p.add_argument('--workers',type=int,default=46);main(p.parse_args())
