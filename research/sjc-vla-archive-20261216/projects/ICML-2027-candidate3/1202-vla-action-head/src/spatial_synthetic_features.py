"""Build the same spatial VLA action features on released TRAIN-parent PDM perturbations."""
import argparse
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from pack_labels import atomic_json
from policy_credit_features import encode as score_features
from policy_credit_panel import PANEL as REAL_PANEL
from residual_panel import ROOT,read,sha
from simscale_panel import read_case
from spatial_synthetic_panel import BASE,PANEL
from spatial_vlm import GRID,CHANNELS,observed_camera
from spatial_vlm_formal import FrozenSpatialPolicy
from spatial_vlm_head import SpatialFrame
from vlm_prefix import ReCogDrivePrefix,configure_runtime,load_pixels,observations,relative_poses

OLD=ROOT/'cache/simscale-prefix-v1'


def project_grid(raw,layout):
    rows,cols=layout
    if raw.shape!=(rows*cols+1,1025,CHANNELS):raise ValueError('Simulation camera native InternViT tiling changed')
    tiled=raw[:-1,1:].reshape(rows,cols,32,32,CHANNELS)
    arranged=tiled.permute(4,0,2,1,3).reshape(1,CHANNELS,rows*32,cols*32)
    return F.adaptive_avg_pool2d(arranged.float(),GRID)[0].permute(1,2,0).to(torch.float16).cpu().numpy()


def layout_from_image(image,tiles):
    with Image.open(image) as picture:w,h=picture.size
    area=tiles-1
    if not 2<=area<=12:raise ValueError('Expected multiple native spatial tiles and the thumbnail')
    possible=[(r,area//r) for r in range(1,area+1) if area%r==0]
    return min(possible,key=lambda rc:abs(w/h-rc[1]/rc[0]))


def setup(folder):
    configure_runtime(folder/'runtime')
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'))
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    vision=ReCogDrivePrefix('cuda:0');actor=FrozenSpatialPolicy(read(REAL_PANEL)['model'],'cuda:0')
    bank={'prefix':np.load(OLD/'prefix.npy',mmap_mode='r'),'aux':np.load(OLD/'aux.npy',mmap_mode='r'),
          'index':{t:i for i,t in enumerate(np.load(OLD/'tokens.npy'))}}
    return vision,actor,bank


@torch.inference_mode()
def visual(encoder,row,bank,verify=False):
    frames,root=read_case(row);frame=frames[3];image=root/frame['cams']['CAM_F0']['data_path']
    group=f'synthetic_reaction_pdm_v1.0-{row["round"]}'
    rawpath=root.parent.parent/'navsim_logs'/group/row['file']
    found,camera=observed_camera({'raw_path':str(rawpath),'frame_index':3,'sensor_root':str(root),'token':frame['token']})
    if found!=image:raise ValueError('Synthetic current camera identity changed')
    aux=observations(frames[:4])[-1]
    old=bank['index'].get(row['uid'])
    if old is None or verify:
        captured=[]
        def tap(_module,_arguments,data):
            raw=data.last_hidden_state
            captured.append(project_grid(raw,layout_from_image(image,len(raw))))
        handle=encoder.model.vision_model.register_forward_hook(tap)
        try:v=encoder.encode(image,frames[:4])
        finally:handle.remove()
        if len(captured)!=1 or not np.array_equal(v['aux'],aux):raise ValueError('Expected one real VLM visual pass')
        grid=captured[0];prefix=v['prefix']
    if old is not None or verify:
        pix,layout=load_pixels(image)
        raw=encoder.model.vision_model(pixel_values=pix.to('cuda:0',torch.bfloat16),
                      output_hidden_states=False,return_dict=True).last_hidden_state
        standalone=project_grid(raw,layout)
        if verify and not np.array_equal(standalone,grid):raise ValueError('One-pass hook differs from original spatial tower')
        if old is not None:
            if not np.array_equal(aux,bank['aux'][old]) or (verify and not np.array_equal(prefix,bank['prefix'][old])):
                raise ValueError('Reused VLM prefix differs')
            prefix=bank['prefix'][old];grid=standalone
    target=relative_poses(frames,3)[4:].astype(np.float32)
    return prefix,grid,camera,aux,target


def rank_job(a):
    state=read(PANEL);rows=state['rows'];lo,hi=state['tier_bounds'][a.tier]
    ids=np.array_split(np.arange(lo,hi),a.world)[a.rank]
    if a.fixture:ids=np.array([0,9216,12288,12289])
    dest=a.out/f'rank-{a.rank:02d}';dest.mkdir(parents=True,exist_ok=True)
    identity={'tier':a.tier,'world':a.world,'rank':a.rank,'indices':ids.tolist(),'panel':sha(PANEL),
              'source':sha(Path(__file__)),'frozen_model':sha(REAL_PANEL)}
    if (dest/'PASS.json').exists():
        if read(dest/'PASS.json')['identity']!=identity:raise ValueError('Conflicting synthetic feature output')
        return
    vision,actor,bank=setup(dest);start=time.monotonic();bsize=16
    blocks=[]
    for begin in range(0,len(ids),64):
        indices=ids[begin:begin+64];part=dest/f'block-{begin:05d}.npz'
        receipt=part.with_suffix('.json')
        if receipt.exists():
            s=read(receipt)
            if s['indices']!=indices.tolist() or s['source']!=identity['source'] or s['sha256']!=sha(part):
                raise ValueError('Invalid prior synthetic block')
            blocks.append(s);continue
        arrays={}
        for k in range(0,len(indices),bsize):
            ii=indices[k:k+bsize]
            packed=[visual(vision,rows[j],bank,verify=a.fixture) for j in ii]
            pref,g,cam,aux,labels=[np.stack(v) for v in zip(*packed,strict=True)]
            pv,gv,cv,av=[torch.as_tensor(x,device='cuda:0') for x in (pref,g,cam,aux)]
            menu,score,feat,choice=score_features(actor,SpatialFrame(pv,gv,cv),av)
            values={'ids':menu.cpu().numpy().astype(np.int16),'base':score.cpu().numpy(),'features':feat.cpu().numpy(),
                    'chosen':choice.cpu().numpy().astype(np.int16),'aux':aux,'teacher_poses':labels,'index':ii}
            for name,x in values.items():arrays.setdefault(name,[]).append(x)
        output={k:np.concatenate(v) for k,v in arrays.items()};output['uid']=np.array([rows[j]['uid'] for j in indices])
        tmp=part.with_suffix('.pending.npz');np.savez(tmp,**output);tmp.replace(part)
        s={'indices':indices.tolist(),'source':identity['source'],'sha256':sha(part),'seconds':time.monotonic()-start}
        atomic_json(receipt,s);blocks.append(s);print(a.rank,begin+len(indices),len(ids),flush=True)
    atomic_json(dest/'PASS.json',{'status':'PASS','identity':identity,'rows':len(ids),'blocks':blocks,'seconds':time.monotonic()-start})


def launch(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world:raise ValueError('Wrong number of assigned devices')
    a.out.mkdir(parents=True,exist_ok=True);jobs=[]
    for r,d in enumerate(devices):
        log=(a.out/f'rank-{r:02d}.log').open('a');argv=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)]
        jobs.append((subprocess.Popen(argv,env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for proc,log in jobs:codes.append(proc.wait());log.close()
    if any(codes):raise RuntimeError(f'Synthetic VLA ranks failed: {codes}')
    blocks=[];found=[];scores=[]
    for r in range(a.world):
        directory=a.out/f'rank-{r:02d}';s=read(directory/'PASS.json')
        for k,b in enumerate(s['blocks']):
            path=directory/f'block-{64*k:05d}.npz'
            if sha(path)!=b['sha256']:raise ValueError('Invalid output shard')
            with np.load(path) as z:
                idx=z['index'];ids=z['ids']
                if not np.array_equal(z['chosen'],np.take_along_axis(ids,z['base'].argmax(1)[:,None],axis=1)[:,0]):raise ValueError('Baseline output mismatch')
                scores.append(ids);found.extend(idx.tolist())
            blocks.append({'path':str(path),'sha256':b['sha256'],'rows':len(idx)})
    expected=np.arange(*read(PANEL)['tier_bounds'][a.tier]).tolist() if not a.fixture else [0,9216,12288,12289]
    if found!=expected:raise ValueError('Incomplete expanded synthetic membership')
    menu=a.out/'menus.npz';np.savez(menu,index=found,ids=np.concatenate(scores))
    if not a.fixture:
        with np.load(BASE/'fixture/menus.npz') as old:
            at={i:j for j,i in enumerate(found)}
            for j,i in enumerate(old['index']):
                if i in at and not np.array_equal(old['ids'][j],np.concatenate(scores)[at[i]]):
                    raise ValueError('Cross-device synthetic candidate cache differs')
    atomic_json(a.out/'PASS.json',{'status':'PASS','rows':len(found),'blocks':blocks,'world':a.world,'tier':a.tier,
                                  'menus':sha(menu),'model':sha(REAL_PANEL),'panel':sha(PANEL)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tier',type=int,choices=range(5),default=0);p.add_argument('--fixture',action='store_true')
    p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out=a.out.resolve()
    launch(a) if a.rank is None else rank_job(a)
