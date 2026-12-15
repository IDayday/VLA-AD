"""Bind the preceding observed front frame and reproject static ground points using causal ego poses."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from spatial_vlm import SpatialEncoder,observed_camera
from spatial_vlm_full_data import ObservationBank
from vlm_adapt_data import Panel
from vlm_extract import raw_log
from vlm_prefix import WEIGHT_SHA256,configure_runtime

CACHE=ROOT/'cache/temporal-images-v1'


def world_from_ego(frame):
    w,x,y,z=frame['ego2global_rotation']
    t=np.eye(4)
    t[:3,:3]=Rotation.from_quat([x,y,z,w]).as_matrix()
    t[:3,3]=frame['ego2global_translation']
    return t


def compose(calibration,old_from_new):
    out=calibration.astype(np.float64).copy()
    r=out[:9].reshape(3,3).copy()
    out[:9]=(r@old_from_new[:3,:3]).ravel()
    out[9:12]+=r@old_from_new[:3,3]
    return out.astype(np.float32)


def selection(panel,world,rank,fixture):
    source=Panel(panel)
    full=ObservationBank(ROOT/'cache/spatial_vlm-full-v1'/source.split,source.split)
    old={(r['raw_path'],r['frame_index']):i for i,r in enumerate(full.source.rows)}
    indices=source.local_rows(world,rank)
    if fixture:
        reused=[];missing=[]
        for i in indices:
            r=source.rows[i]
            (reused if (r['raw_path'],r['frame_index']-1) in old else missing).append(i)
        indices=np.array(reused[:3]+missing[:3])
        if len(indices)!=6:raise ValueError('Fixture needs both reuse and raw image decoding')
    return source,full,old,indices


def worker(a):
    import torch
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source,full,lookup,indices=selection(a.panel,a.world,a.rank,a.fixture)
    dest=a.out/f'rank-{a.rank:02d}'
    ident={'panel':a.panel,'panel_sha256':source.panel_sha256,'rank':a.rank,'world':a.world,'indices':indices.tolist(),
           'weight':WEIGHT_SHA256,'source':sha(Path(__file__)),'current_cache':sha(full.root/'PASS.json')}
    if (dest/'PASS.json').is_file():
        if read(dest/'PASS.json')['identity']!=ident:raise ValueError('Different temporal cache inputs')
        return
    configure_runtime(a.out/'runtime'/f'rank-{a.rank}')
    needed={}
    for i in indices:
        r=source.rows[i];loc=lookup.get((r['raw_path'],r['frame_index']-1))
        if loc is not None and loc not in needed:needed[loc]=len(needed)
    if len(needed)!=len(set(needed.values())):raise ValueError('Ambiguous previous cache identity')
    saved,old_camera=full.read(list(needed)) if needed else (None,None)
    encoder=SpatialEncoder('cuda:0')
    tmp=Path(tempfile.mkdtemp(prefix=f'.rank{a.rank:02d}-',dir=a.out))
    grid=np.lib.format.open_memmap(tmp/'previous.npy',mode='w+',dtype=np.float16,shape=(len(indices),16,32,1024))
    registered=np.empty((len(indices),28),dtype=np.float32);bare=np.empty_like(registered)
    stamps=[];prior_tokens=[];reused=[];max_raw=0.;max_pixel=0.;pixel_checks=0;start=time.monotonic()
    for j,i in enumerate(indices):
        row=source.rows[i];point=row['frame_index'];log=raw_log(row['raw_path'])
        if point<3 or log[point]['token']!=row['token']:raise ValueError('Invalid causal image history')
        now,prev=log[point],log[point-1]
        prev_row={**row,'token':prev['token'],'frame_index':point-1}
        image,cal=observed_camera(prev_row)
        loc=lookup.get((row['raw_path'],point-1))
        if loc is None:
            grid[j]=encoder.encode(image)[0]
        else:
            if full.source.tokens[loc]!=prev['token'] or not np.array_equal(cal,old_camera[needed[loc]]):
                raise ValueError('Previous image source/calibration differs from saved current image')
            grid[j]=saved[needed[loc]]
            if a.fixture:
                direct,_=encoder.encode(image);error=np.max(np.abs(direct.astype(np.float32)-grid[j]))
                if error!=0:raise ValueError('Previously saved camera grid changed')
                max_raw=max(max_raw,float(error))
        delta=(int(now['timestamp'])-int(prev['timestamp']))*1e-6
        if delta<=0:raise ValueError('Previous frame is contemporaneous or in the future')
        old_from_new=np.linalg.solve(world_from_ego(prev),world_from_ego(now))
        registered[j]=compose(cal,old_from_new);bare[j]=cal
        if a.fixture:
            import cv2
            from spatial_vlm import camera_pixels
            xy=np.stack(np.meshgrid([3.,8.,15.,27.,40.],[-4.,0.,4.]),axis=-1).reshape(-1,2)
            homogeneous=np.column_stack([xy,np.zeros(len(xy)),np.ones(len(xy))])
            old_xyz=(homogeneous@old_from_new.T)[:,:3]
            external=old_xyz@cal[:9].reshape(3,3).T+cal[9:12]
            px=cv2.projectPoints(external,np.zeros(3),np.zeros(3),cal[12:21].reshape(3,3).astype(float),
                                 cal[21:26].astype(float))[0][:,0]
            mapped,visible,_=camera_pixels(torch.tensor(xy[None]),torch.tensor(registered[j,None]))
            valid=visible[0].numpy()
            if not valid.any():raise ValueError('Projection fixture has no front-visible physical point')
            error=float(np.max(np.abs(px[valid]-mapped[0].numpy()[valid])))
            if error>.005:raise ValueError('Causal two-pose geometric projection differs from OpenCV')
            max_pixel=max(max_pixel,error);pixel_checks+=int(valid.sum())
        stamps.append(delta);prior_tokens.append(prev['token']);reused.append(loc is not None)
        if j%256==255:print(a.panel,a.rank,j+1,len(indices),flush=True)
    grid.flush();del grid
    np.savez(tmp/'camera.npz',indices=indices,earlier=registered,previous_camera=bare,delta_s=stamps,
             previous_token=prior_tokens,token=[source.tokens[i] for i in indices],reused=reused)
    atomic_json(tmp/'PASS.json',{'status':'PASS','identity':ident,'rows':len(indices),'reused':sum(reused),'extracted':len(indices)-sum(reused),
          'max_reuse_check':max_raw,'opencv_checks':pixel_checks,'max_opencv_pixel_error':max_pixel,
          'seconds':time.monotonic()-start,'contains_supervision':False})
    tmp.rename(dest)


def join(a):
    source=Panel(a.panel);all_rows=[];reused=0;decoded=0;elapsed=[];clock=[]
    for rank in range(a.world):
        where=a.out/f'rank-{rank:02d}';r=read(where/'PASS.json')
        with np.load(where/'camera.npz') as z:
            ii=z['indices'];clock.extend(z['delta_s']);all_rows.extend(ii.tolist())
            if list(z['token'])!=[source.tokens[i] for i in ii] or r['identity']['panel_sha256']!=source.panel_sha256:
                raise ValueError('Temporal observation inventory changed')
        if r['status']!='PASS' or r['identity']['rank']!=rank:raise ValueError('Bad temporal shard')
        reused+=r['reused'];decoded+=r['extracted'];elapsed.append(r['seconds'])
    if not a.fixture and sorted(all_rows)!=list(range(len(source.tokens))):raise ValueError('Temporal observations incomplete')
    if len(set(all_rows))!=len(all_rows):raise ValueError('Duplicated temporal rows')
    atomic_json(a.out/'PASS.json',{'status':'PASS','rows':len(all_rows),'reused':reused,'extracted':decoded,
             'panel':a.panel,'panel_sha256':source.panel_sha256,'world':a.world,'max_rank_s':max(elapsed),
             'delta_s_quantiles':np.quantile(clock,[0,.05,.5,.95,1]).tolist(),'contains_supervision':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('extract','join'));p.add_argument('--fixture',action='store_true')
    p.add_argument('--panel',choices=('TRAIN','TRAIN-20k','TUNE-dev'),required=True);p.add_argument('--world',type=int,default=16)
    p.add_argument('--rank',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if a.phase=='join':join(a)
    else:
        a.rank=a.rank if a.rank is not None else int(os.environ.get('LOCAL_RANK','0'))
        worker(a)
