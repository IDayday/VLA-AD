"""Compute four raw-camera VLA emissions through the official AgentInput interface with deterministic local frames."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from credit_inertia_agentinput import camera_fields,states,prefix_states,wrap
from credit_inertia_agentinput_export import requests
from credit_inertia_formal_data import frame_window
from four_frame_emissions import MODES
from pack_labels import atomic_json
from policy_credit_features import encode as menu_encode
from policy_credit_panel import PANEL
from residual_panel import ROOT,read,sha
from spatial_vlm import SpatialEncoder
from spatial_vlm_head import SpatialFrame
from spatial_vlm_formal import FrozenSpatialPolicy
from tracking_geometry import activate_runtime
from vlm_prefix import ReCogDrivePrefix,configure_runtime

BASE=ROOT/'cache/legal-four-v1'


def request_four(row):
    from navsim.common.dataclasses import AgentInput,SensorConfig
    _,raw=frame_window(row);directory=Path(row['sensor_root']);sensor=SensorConfig.build_no_sensors()
    available=[i for i,f in enumerate(raw) if (f.get('cams',{}).get('CAM_F0') or {}).get('data_path') and (directory/f['cams']['CAM_F0']['data_path']).is_file()]
    if 3 not in available:raise ValueError('Expected a genuine current image')
    sensor.cam_f0=available
    # Reduced private scene dictionaries may omit disabled cameras. The official loader still looks up all names.
    names=('CAM_F0','CAM_L0','CAM_L1','CAM_L2','CAM_R0','CAM_R1','CAM_R2','CAM_B0')
    clean=[{**f,'cams':{k:f['cams'].get(k,{}) for k in names}} for f in raw]
    agent=AgentInput.from_scene_dict_list(clean,directory,4,sensor)
    for cameras in agent.cameras:
        for camera in vars(cameras).values():camera.camera_path=None
    return agent,raw


def history(x,snapshot):
    cur=x[-1].copy()
    if snapshot:
        cur[:3]=0.
        return np.repeat(cur[None],4,axis=0)
    a=x.copy()
    if len(a)==1:
        vx,vy=cur[3:5];c=np.cos(cur[2]);s=np.sin(cur[2]);v=np.array([c*vx-s*vy,s*vx+c*vy])
        four=np.repeat(cur[None],4,axis=0);four[:,:2]-=(np.arange(3,-1,-1)*.5)[:,None]*v
        return four
    while len(a)<4:
        earlier=a[0].copy();earlier[:2]=2*a[0,:2]-a[1,:2];earlier[2]=wrap(a[0,2]+wrap(a[0,2]-a[1,2]))
        a=np.concatenate([earlier[None],a])
    return a


@torch.inference_mode()
def infer_request(agent,prefix,vision,actor,memo,force):
    local=states(agent);menu=np.full((2,4,64),-1,np.int16);q=np.zeros((2,4,64),np.float32)
    a=np.full((2,4),-1,np.int16);valid=np.zeros(4,bool);rechecks=0
    for j,views in enumerate(agent.cameras):
        field=camera_fields(views.cam_f0)
        if field is None:continue
        rgb,cal=field;valid[j]=True
        visible=sha256(np.ascontiguousarray(rgb)).digest()+sha256(cal.tobytes()).digest()
        grid=None
        for m in range(2):
            x=history(local[:j+1],m==1);fingerprint=visible+x.tobytes()
            old=memo.get(fingerprint)
            if old is None or force:
                lang=prefix.encode(rgb,prefix_states(x))
                if grid is None:grid=vision.encode(rgb)[0]
                p,g,c,aux=[torch.as_tensor(v[None],device='cuda:0') for v in (lang['prefix'],grid,cal,lang['aux'])]
                ids,score,_,best=menu_encode(actor,SpatialFrame(p,g,c),aux)
                new=(ids[0].cpu().numpy().astype(np.int16),score[0].cpu().numpy(),int(best[0]))
                if old is not None:
                    for v,z in zip(new,old,strict=True):np.testing.assert_array_equal(v,z)
                    rechecks+=1
                memo[fingerprint]=new;old=new
            menu[m,j],q[m,j],a[m,j]=old
    return menu,q,a,valid,local,rechecks


def fixture_indices(entries):
    for j in range(len(entries)-3):
        group=entries[j:j+4]
        if len({r['raw_path'] for r in group})==1 and [r['frame_index'] for r in group]==list(range(group[0]['frame_index'],group[0]['frame_index']+4)):
            return np.arange(j,j+4)
    raise ValueError('A four-point independent replay fixture is required')


def rank_job(a,whole):
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'))
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rt=a.out/f'runtime-{a.rank:02d}';activate_runtime('v2.2',rt);configure_runtime(rt)
    source=fixture_indices(whole) if a.fixture else np.array_split(np.arange(len(whole)),a.world)[a.rank]
    fp=a.out/f'rank-{a.rank:02d}.npz';receipt=fp.with_suffix('.json')
    ident={'scope':a.scope,'world':a.world,'rank':a.rank,'index':source.tolist(),'source':sha(Path(__file__)),
          'code':sha(ROOT/'src/credit_inertia_agentinput.py'),'weights':sha(PANEL)}
    if receipt.is_file():
        if ident!=read(receipt)['identity'] or sha(fp)!=read(receipt)['digest']:raise ValueError('Changed legal emission')
        return
    prefix=ReCogDrivePrefix();vis=SpatialEncoder('cuda:0');actor=FrozenSpatialPolicy(read(PANEL)['model'],'cuda:0')
    records=[];names=[];scheduler=[];rechecks=0;memo={}
    for j,i in enumerate(source):
        agent,raw=request_four(whole[i])
        menu,q,actions,valid,local,checks=infer_request(agent,prefix,vis,actor,memo,a.fixture)
        records.append((menu,q,actions,valid,local));rechecks+=checks
        # The source tokens and clock are audit and online-scheduling metadata, outside infer_request.
        names.append([f['token'] for f in raw]);scheduler.append([int(f['timestamp']) for f in raw])
        if (j+1)%48==0:print(a.rank,j+1,len(source),flush=True)
    menus,q,actions,valid,local=[np.stack(x) for x in zip(*records,strict=True)]
    tmp=fp.with_suffix('.pending.npz')
    np.savez_compressed(tmp,index=source,token=[whole[i]['token'] for i in source],history=names,schedule_clock=scheduler,
             ids=menus,score=q,action=actions,valid=valid,local=local);tmp.replace(fp)
    atomic_json(receipt,{'status':'PASS','identity':ident,'digest':sha(fp),'repeated_emission_recomputations':rechecks})


def run(a):
    whole=requests(a.scope);a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:return rank_job(a,whole)
    slots=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(slots)!=a.world or len(set(slots))!=a.world:raise ValueError('Requested GPU layout differs')
    jobs=[]
    for r,d in enumerate(slots):
        log=(a.out/f'worker-{r:02d}.log').open('a');jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                  env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for child,log in jobs:codes.append(child.wait());log.close()
    if any(codes):raise RuntimeError(f'Four-frame standard inputs failed {codes}')
    data={};repeat=0
    for r in range(a.world):
        f=a.out/f'rank-{r:02d}.npz';s=read(f.with_suffix('.json'))
        if s['digest']!=sha(f):raise ValueError('Invalid standard input shard')
        repeat+=s['repeated_emission_recomputations']
        with np.load(f) as z:
            for k in z.files:data.setdefault(k,[]).append(z[k])
    merged={k:np.concatenate(v) for k,v in data.items()}
    ids=fixture_indices(whole) if a.fixture else np.arange(len(whole))
    np.testing.assert_array_equal(ids,merged['index'])
    if a.fixture and repeat<9:raise ValueError('No independent repeated snapshot verification')
    if not a.fixture and a.scope=='TUNE-dev':
        with np.load(BASE/'fixture/emissions.npz') as z:
            for k in ('ids','score','action','valid','local'):np.testing.assert_array_equal(z[k],merged[k][z['index']])
    f=a.out/'emissions.npz';np.savez_compressed(f,**merged)
    atomic_json(a.out/'PASS.json',{'status':'PASS','rows':len(ids),'scope':a.scope,'world':a.world,'sha256':sha(f),'fixture':a.fixture,
       'sensor_input':'official AgentInput only; fixed public rig, camera_path cleared; scheduling metadata excluded from emission','repeat_rechecks':repeat})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'),required=True)
    p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int);p.add_argument('--fixture',action='store_true');p.add_argument('--out',type=Path)
    a=p.parse_args();a.out=(a.out or BASE/('fixture' if a.fixture else a.scope)).resolve();run(a)
